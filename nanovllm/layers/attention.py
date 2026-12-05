import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
    HAS_FLASH_ATTN = True
except ImportError:
    flash_attn_varlen_func = None
    flash_attn_with_kvcache = None
    HAS_FLASH_ATTN = False

from nanovllm.experimental.quantization.kv_cache_int8 import (
    gather_dequant_kvcache_int8,
    paged_attention_decode_int8_triton,
    store_kvcache_int8,
)
from nanovllm.kernels.paged_attention_decode import paged_attention_decode_triton
from nanovllm.utils.context import get_context


def _sdpa_varlen_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softmax_scale: float,
    block_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    当环境中无 flash-attn C++ 扩展（如 PyTorch 2.14 + CUDA 13 + Python 3.13）时的
    原生 PyTorch SDPA 变长因果注意力回退路径，支持 Paged KV Block Table 寻址与 GQA。
    """
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    out = torch.empty_like(q)
    num_seqs = len(cu_q) - 1
    use_gqa = q.size(1) != (k.size(2) if block_table is not None else k.size(1))

    for b in range(num_seqs):
        qs, qe = cu_q[b], cu_q[b + 1]
        ks, ke = cu_k[b], cu_k[b + 1]
        q_len = qe - qs
        k_len = ke - ks
        if q_len == 0:
            continue

        qb = q[qs:qe].transpose(0, 1).unsqueeze(0)  # [1, H_q, q_len, D]
        if block_table is not None:
            block_size = k.size(1)
            num_blks = (k_len + block_size - 1) // block_size
            blk_ids = block_table[b, :num_blks].long()
            kb_flat = k[blk_ids].reshape(-1, k.size(2), k.size(3))[:k_len]
            vb_flat = v[blk_ids].reshape(-1, v.size(2), v.size(3))[:k_len]
            kb = kb_flat.transpose(0, 1).unsqueeze(0)
            vb = vb_flat.transpose(0, 1).unsqueeze(0)
        else:
            kb = k[ks:ke].transpose(0, 1).unsqueeze(0)
            vb = v[ks:ke].transpose(0, 1).unsqueeze(0)

        if q_len == k_len:
            attn_mask = None
            is_causal = True
        else:
            offset = k_len - q_len
            q_pos = torch.arange(offset, k_len, device=q.device)[:, None]
            k_pos = torch.arange(k_len, device=q.device)[None, :]
            attn_mask = k_pos <= q_pos
            is_causal = False

        ob = F.scaled_dot_product_attention(
            qb,
            kb,
            vb,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=softmax_scale,
            enable_gqa=use_gqa,
        )
        out[qs:qe] = ob[0].transpose(0, 1)
    return out


"""
为什么cache不需要传 k_cache_stride？
因为 k_cache 是专门独立分配的一整块连续显存
（形状通常为 [num_blocks, block_size, num_kv_heads, head_dim]）。
外部函数的 assert k_cache.stride(1) == D 已经保证了它在每个槽位（Slot）内部和槽位之间
都是紧密排列、没有夹杂其他数据的。所以在核函数里直接用 slot * D 就能算出偏移量，的步长固定就是 D

v也同理


key_stride为什么不能直接用 D（即 num_kv_heads * head_dim）？
在大模型中，通常会用一个大的线性层 qkv_proj 一次性算出拼接在一起的 [Q, K, V]，
然后再通过切片（Slice/Split）分离出 q, k, v。
切片后的 k 在内存中并不是独立连续的——第 0 个 Token 的 k 和第 1 个 Token 的 k 之间，还夹着 q 和 v 的数据。
因此，必须传入真实的 key.stride(0)，通过 idx * key_stride 才能准确跳到第 idx 个 Token 的 key 所在位置。
"""

@triton.jit     #装饰器，将 Python 函数编译为在 GPU 上运行的机器码。
def store_kvcache_kernel(
    key_ptr,        # 当前步计算出的 key 张量在显存中的起始指针,[N, num_kv_heads, head_dim]
    key_stride,     # 在 key 张量中，第 0 维（即 Token 维度）每跨过 1 个 Token，在物理内存中需要跳过的元素个数
    value_ptr,
    value_stride,   # 同上
    k_cache_ptr,    # 预先分配好的全局 Key 缓存池在显存中的起始指针
    v_cache_ptr,    # 预先分配好的全局 Value 缓存池在显存中的起始指针
    slot_mapping_ptr,   # 槽位映射表张量在显存中的起始指针
    D: tl.constexpr   #编译期常量，表示一个 Token 的所有 K Head 拼接后的维度，同时也是所有 V Head 拼接后的维度（即 num_kv_heads * head_dim）
):
    """
    并发地把当前步算出来的每个Token的key和value，按照slot_mapping指引的位置，精准写入全局KV Cache显存池中
    """
    idx = tl.program_id(0)                  # 获取当前线程块（Program）的 ID，第 idx 个线程块专门负责搬运第 idx 个 Token 的数据
    slot = tl.load(slot_mapping_ptr + idx)  # 读取第 idx 个 Token 应该存入 KV Cache 的哪个物理槽位（Slot）
    if slot == -1:
        return
    
    key_offsets = idx * key_stride + tl.arange(0, D)    # 定位到当前第 idx 个 Token 在输入张量 key 中的连续内存地址（长度为 D）
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)      # 将该 Token 的 key 和 value 向量从全局显存加载到 GPU 寄存器中
    
    cache_offsets = slot * D + tl.arange(0 ,D)      # 根据查到的物理槽位 slot，计算出在 k_cache 和 v_cache 中的目标内存地址
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)    # 将寄存器里的 key 和 value 写入 KV Cache 对应的槽位中

    # 理解：一个token对应一个cache中的slot位置，D是两个token的k或v在cache中的间隔，因此slot从0开始的话，slot*D就是先算出当前token k_cache的首地址
    # 但是在原来的key,value张量中，两个token的k/v之间的间隔（元素个数）不等于D（QKV拼在一个大张量里了），因此要拿到实际的间隔key_stride

def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    """
    负责检查输入 Tensor 的形状和内存布局，然后启动 Triton Kernel，将 Key、Value 写入 KV Cache
    """
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    # 1.检查 Key 和 Value 的最后一维是否连续 -> 保证同一个 Head 内部的元素在显存中连续存储
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    # 2.检查相邻 Head 之间的内存跨度 -> 保证同一个 Token 的不同 Head 在显存中紧密排列
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    # 3.检查 KV Cache 中相邻 Token Slot 的内存跨度 -> 每个 Slot 存储 D 个 Key 元素或 D 个 Value 元素
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    # 4.确保每个 Token 都有对应的物理 Slot
    assert slot_mapping.numel() == N
    # 5.启动 Triton Kernel
    # grid=(N,)：启动 N 个 Triton Program，每个 Program 负责一个 Token
    # key.stride(0)：相邻 Token 的 Key 起始位置之间的元素跨度
    # value.stride(0)：相邻 Token 的 Value 起始位置之间的元素跨度
    # D：每个 Token 的 Key 或 Value 向量长度
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        # 初始化空 KV Cache，实际 Cache 由外部创建并绑定
        self.k_cache = self.v_cache = torch.tensor([])
        self.k_scale = self.v_scale = None
        self.kv_cache_dtype = "auto"
        self.decode_attn_backend = "flash_attn"

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        # 1. 获取本轮推理上下文,包括 Prefill/Decode 状态、slot_mapping、block_tables 等
        context = get_context()

        # 2. 获取当前 Attention 层的 KV Cache
        k_cache, v_cache = self.k_cache, self.v_cache
        is_int8 = self.kv_cache_dtype == "int8"

        # 3. 如果 KV Cache 已初始化，则将本轮计算得到的 K、V 写入 Cache
        if k_cache.numel() and v_cache.numel():
            if is_int8:
                store_kvcache_int8(k, v, k_cache, v_cache, self.k_scale, self.v_scale, context.slot_mapping)
            else:
                store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        # 一次hybrid调度（调度层）会分出prefill_seqs和decode_seqs两组串行执行（算子层）
        # 4. Prefill组：变长路径：Prefill / Chunked Prefill / 旧 mixed
        if context.is_prefill:
            block_table_arg = context.block_tables
            # 如果存在 Block Table，说明命中 Prefix Cache 或有历史 Chunk  否则就是纯新鲜 Prefill，无历史缓存
            if context.block_tables is not None:
                if is_int8:
                    # 仅按需收集并反量化当前 Prefill 批次的活跃历史 Token，继续复用 Tensor Core FA2
                    k, v = gather_dequant_kvcache_int8(
                        k_cache,
                        v_cache,
                        self.k_scale,
                        self.v_scale,
                        context.block_tables,
                        context.cu_seqlens_k,
                        context.max_seqlen_k,
                        context.total_k,
                        out_dtype=q.dtype,
                    )
                    block_table_arg = None
                else:   
                    k, v = k_cache, v_cache
            if HAS_FLASH_ATTN:
                o = flash_attn_varlen_func(q, k, v,
                                           max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                           max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                           softmax_scale=self.scale, causal=True, block_table=block_table_arg)
            else:
                o = _sdpa_varlen_fallback(
                    q,
                    k,
                    v,
                    cu_seqlens_q=context.cu_seqlens_q,
                    cu_seqlens_k=context.cu_seqlens_k,
                    softmax_scale=self.scale,
                    block_table=block_table_arg,
                )
        # 5. Decode 组：定长 q_len=1 Decode 路径，支持 CUDA Graph Replay
        else:
            # 当前 Token 的 KV 已经在步骤 3 写入 Cache
            # 因此只需提供 Q 和历史 KV Cache 即可计算 Attention
            if is_int8:
                o = paged_attention_decode_int8_triton(
                    q,
                    k_cache,
                    v_cache,
                    self.k_scale,
                    self.v_scale,
                    block_tables=context.block_tables,
                    context_lens=context.context_lens,
                    scale=self.scale,
                )
            elif self.decode_attn_backend == "triton" or not HAS_FLASH_ATTN:
                o = paged_attention_decode_triton(
                    q,
                    k_cache,
                    v_cache,
                    block_tables=context.block_tables,
                    context_lens=context.context_lens,
                    scale=self.scale,
                )
            else:
                o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                            cache_seqlens=context.context_lens, block_table=context.block_tables,
                                            softmax_scale=self.scale, causal=True)
        return o