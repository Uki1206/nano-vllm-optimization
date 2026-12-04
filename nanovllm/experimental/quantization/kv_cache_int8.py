import torch
import triton
import triton.language as tl


@triton.jit
def store_kvcache_int8_kernel(
    key_ptr,              # [N, H_kv, D] (BF16 / FP16)
    key_stride_n,
    key_stride_h,
    value_ptr,            # [N, H_kv, D]
    value_stride_n,
    value_stride_h,
    k_cache_ptr,          # [num_blocks, block_size, H_kv, D] (int8)
    v_cache_ptr,          # [num_blocks, block_size, H_kv, D] (int8)
    k_scale_ptr,          # [num_blocks, block_size, H_kv] (fp16)
    v_scale_ptr,          # [num_blocks, block_size, H_kv] (fp16)
    slot_mapping_ptr,     # [N] (int32)
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """
    在线对称 Per-Token Per-Head INT8 量化并写入 Paged KV Cache。

    Grid = (N, H_KV)：每个 Program 负责 1 个 Token 的 1 个 KV Head（长度 HEAD_DIM）。
    - Graph-safe：slot == -1 直接返回，无 Host 同步与动态显存分配。
    - 写入 int8 KV 同时写入对应 fp16 scale（总显存较 BF16 减少 ~49.2%，容量提升 1.97x）。
    """
    token_idx = tl.program_id(0)
    kv_head = tl.program_id(1)

    slot = tl.load(slot_mapping_ptr + token_idx)
    if slot == -1:
        return

    offs_d = tl.arange(0, HEAD_DIM)

    # 加载当前 Token 当前 KV Head 的 K、V 向量并升至 FP32 计算 scale
    k = tl.load(key_ptr + token_idx * key_stride_n + kv_head * key_stride_h + offs_d).to(tl.float32)
    v = tl.load(value_ptr + token_idx * value_stride_n + kv_head * value_stride_h + offs_d).to(tl.float32)

    k_scale_f16 = tl.maximum(tl.max(tl.abs(k), axis=0) / 127.0, 1e-6).to(tl.float16)
    v_scale_f16 = tl.maximum(tl.max(tl.abs(v), axis=0) / 127.0, 1e-6).to(tl.float16)
    k_scale = tl.maximum(k_scale_f16.to(tl.float32), 1e-6)
    v_scale = tl.maximum(v_scale_f16.to(tl.float32), 1e-6)

    # 四舍五入（round-half-away-from-zero）并截断至 [-127, 127]
    k_scaled = k / k_scale
    k_round = tl.where(k_scaled >= 0.0, tl.floor(k_scaled + 0.5), tl.ceil(k_scaled - 0.5))
    k_q = tl.minimum(tl.maximum(k_round, -127.0), 127.0).to(tl.int8)

    v_scaled = v / v_scale
    v_round = tl.where(v_scaled >= 0.0, tl.floor(v_scaled + 0.5), tl.ceil(v_scaled - 0.5))
    v_q = tl.minimum(tl.maximum(v_round, -127.0), 127.0).to(tl.int8)

    # 写入全局连续物理 Slot：k_cache 扁平视图为 [total_slots, H_KV, HEAD_DIM]，total_slots = num_blocks * block_size
    cache_base = (slot * H_KV + kv_head) * HEAD_DIM + offs_d
    tl.store(k_cache_ptr + cache_base, k_q)
    tl.store(v_cache_ptr + cache_base, v_q)

    scale_offset = slot * H_KV + kv_head
    tl.store(k_scale_ptr + scale_offset, k_scale_f16)
    tl.store(v_scale_ptr + scale_offset, v_scale_f16)


def store_kvcache_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """在线 INT8 KV Cache 量化写入入口。"""
    N, num_kv_heads, head_dim = key.shape
    D = num_kv_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert k_cache.dtype == torch.int8 and v_cache.dtype == torch.int8
    assert k_scale.dtype == torch.float16 and v_scale.dtype == torch.float16
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert k_scale.stride(1) == num_kv_heads and v_scale.stride(1) == num_kv_heads
    assert slot_mapping.numel() == N

    grid = (N, num_kv_heads)
    store_kvcache_int8_kernel[grid](
        key, key.stride(0), key.stride(1),
        value, value.stride(0), value.stride(1),
        k_cache, v_cache,
        k_scale, v_scale,
        slot_mapping,
        H_KV=num_kv_heads,
        HEAD_DIM=head_dim,
        num_warps=4,
    )


@triton.jit
def paged_attention_decode_int8_kernel(
    q_ptr,              # [B, H_q, D] (BF16 / FP16)
    k_cache_ptr,        # [num_blocks, block_size, H_kv, D] (int8)
    v_cache_ptr,        # [num_blocks, block_size, H_kv, D] (int8)
    k_scale_ptr,        # [num_blocks, block_size, H_kv] (fp16)
    v_scale_ptr,        # [num_blocks, block_size, H_kv] (fp16)
    block_tables_ptr,   # [B, max_num_blocks] (int32)
    context_lens_ptr,   # [B] (int32)
    out_ptr,            # [B, H_q, D] (BF16 / FP16)
    scale,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_vb, stride_vt, stride_vh, stride_vd,
    stride_ksb, stride_kst, stride_ksh,
    stride_vsb, stride_vst, stride_vsh,
    stride_bt_b, stride_bt_blk,
    stride_ob, stride_oh, stride_od,
    GQA_GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """
    Graph-safe GQA Decode PagedAttention + INT8 寄存器内融合反量化 Triton Kernel。

    与 M2 的 BF16 Kernel 共享完全一致的网格与 Online Softmax 架构，核心升级：
    - 从全局显存读取 INT8 压缩 KV Tile（HBM 读带宽减半）及对应 FP16 Scale；
    - 直接在寄存器内执行 `int8 -> fp32 * scale` 反量化并与 Q 做点积/V 累加，
      绝不在全局显存物化临时 FP16/BF16 KV 张量；
    - 完全兼容 CUDA Graph Bucket 静态回放（context_len <= 0 写零返回）。
    """
    seq_idx = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // GQA_GROUP_SIZE

    seq_len = tl.load(context_lens_ptr + seq_idx)
    offs_d = tl.arange(0, HEAD_DIM)
    out_offsets = seq_idx * stride_ob + q_head * stride_oh + offs_d * stride_od

    if seq_len <= 0:
        tl.store(out_ptr + out_offsets, tl.zeros([HEAD_DIM], dtype=tl.float32).to(out_ptr.dtype.element_ty))
        return

    q_offsets = seq_idx * stride_qb + q_head * stride_qh + offs_d * stride_qd
    q = tl.load(q_ptr + q_offsets).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    num_pages = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_sub_tiles: tl.constexpr = BLOCK_SIZE // BLOCK_N
    offs_sub = tl.arange(0, BLOCK_N)

    for page_idx in range(0, num_pages):
        phys_block = tl.load(block_tables_ptr + seq_idx * stride_bt_b + page_idx * stride_bt_blk)   # 根据当前序列号 seq_idx 和逻辑页号 page_idx 查页表，拿到实际的物理块编号。
        page_token_base = page_idx * BLOCK_SIZE    # 记录当前逻辑页的第 0 个 Token 在整条序列中的全局位置，供内层循环判断是否越过 seq_len

        for sub_idx in range(0, num_sub_tiles):
            tile_in_page = sub_idx * BLOCK_N + offs_sub #（页内相对偏移）：用于计算物理显存地址。因为同一页内的 Token 在物理显存中是连续存放的，只需用 phys_block 加上 tile_in_page 就能精确定位
            logical_pos = page_token_base + tile_in_page#（序列全局位置，范围 0 .. num_pages * BLOCK_SIZE - 1）：只用于和 seq_len 比较，生成布尔掩码 mask_n，拦住最后一页末尾的无效空槽。
            mask_n = logical_pos < seq_len

            # 1. 读取 INT8 K Tile 与 FP16 K Scale，并在寄存器中融合反量化
            k_ptrs = (
                k_cache_ptr
                + phys_block * stride_kb
                + tile_in_page[:, None] * stride_kt # tile_in_page[:, None]： [BLOCK_N, 1]
                + kv_head * stride_kh
                + offs_d[None, :] * stride_kd   # offs_d[None, :]： [1, head_dim]，广播相加变为[BLOCK_N, HEAD_DIM]二维矩阵
            )
            ks_ptrs = (
                k_scale_ptr
                + phys_block * stride_ksb
                + tile_in_page * stride_kst
                + kv_head * stride_ksh
            )
                # 读到寄存器，在寄存器内反量化到fp32 计算tile
            k_i8 = tl.load(k_ptrs, mask=mask_n[:, None], other=0)
            k_s = tl.load(ks_ptrs, mask=mask_n, other=0.0).to(tl.float32)
            k_tile = k_i8.to(tl.float32) * k_s[:, None]

            # 2. 缩放点积 + Online Softmax
            qk = tl.sum(k_tile * q[None, :], axis=1) * scale
            qk = tl.where(mask_n, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_n, tl.exp(qk - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            # 3. 读取 INT8 V Tile 与 FP16 V Scale，在寄存器中融合反量化并累加输出
            v_ptrs = (
                v_cache_ptr
                + phys_block * stride_vb
                + tile_in_page[:, None] * stride_vt
                + kv_head * stride_vh
                + offs_d[None, :] * stride_vd
            )
            vs_ptrs = (
                v_scale_ptr
                + phys_block * stride_vsb
                + tile_in_page * stride_vst
                + kv_head * stride_vsh
            )
            v_i8 = tl.load(v_ptrs, mask=mask_n[:, None], other=0)
            v_s = tl.load(vs_ptrs, mask=mask_n, other=0.0).to(tl.float32)
            v_tile = v_i8.to(tl.float32) * v_s[:, None]

            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new
            l_i = l_new

    out = acc / l_i
    tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty))


def paged_attention_decode_int8_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
    block_n: int = 64,
) -> torch.Tensor:
    """Graph-safe INT8 融合反量化 Decode PagedAttention 入口。"""
    squeeze_seq_dim = False
    if q.ndim == 4:
        assert q.size(1) == 1
        q = q.squeeze(1)
        squeeze_seq_dim = True

    B, H_q, D = q.shape
    _, block_size, H_kv, D_k = k_cache.shape
    assert D == D_k
    assert H_q % H_kv == 0
    assert block_size % block_n == 0
    assert k_cache.dtype == torch.int8 and v_cache.dtype == torch.int8

    out = torch.empty_like(q)
    grid = (B, H_q)
    paged_attention_decode_int8_kernel[grid](
        q,
        k_cache, v_cache,
        k_scale, v_scale,
        block_tables, context_lens,
        out,
        scale,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
        v_scale.stride(0), v_scale.stride(1), v_scale.stride(2),
        block_tables.stride(0), block_tables.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        GQA_GROUP_SIZE=H_q // H_kv,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        HEAD_DIM=D,
        num_warps=4,
    )

    if squeeze_seq_dim:
        return out.unsqueeze(1)
    return out


@triton.jit
def gather_dequant_kvcache_int8_kernel(
    k_cache_ptr,          # [num_blocks, block_size, H_kv, D] (int8)
    v_cache_ptr,          # [num_blocks, block_size, H_kv, D] (int8)
    k_scale_ptr,          # [num_blocks, block_size, H_kv] (fp16)
    v_scale_ptr,          # [num_blocks, block_size, H_kv] (fp16)
    block_tables_ptr,     # [B, max_num_blocks] (int32)
    cu_seqlens_k_ptr,     # [B + 1] (int32)
    k_out_ptr,            # [total_k, H_kv, D] (BF16 / FP16)
    v_out_ptr,            # [total_k, H_kv, D] (BF16 / FP16)
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_ksb, stride_kst, stride_ksh,
    stride_bt_b, stride_bt_blk,
    stride_ok_n, stride_ok_h, stride_ok_d,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """
    仅在 Prefix Cache 命中或 Chunked Prefill（block_tables != None）时调用：
    按需从 INT8 Paged KV Cache 中收集并反量化当前 Prefill 批次活跃的 total_k 个 Token，
    供 Tensor Core FlashAttention-2 (flash_attn_varlen_func) 计算，避免反量化整块显存池。
    """
    seq_idx = tl.program_id(0)
    tok_in_seq = tl.program_id(1)
    kv_head = tl.program_id(2)          # grid = (B, max_seq_len, H_kv)，每个线程块只处理单个序列的单个 Token 的单个 KV Head（共 HEAD_DIM 个元素）

    seq_start = tl.load(cu_seqlens_k_ptr + seq_idx)
    seq_end = tl.load(cu_seqlens_k_ptr + seq_idx + 1)
    seq_len = seq_end - seq_start
    if tok_in_seq >= seq_len:
        return

    page_idx = tok_in_seq // BLOCK_SIZE
    in_page = tok_in_seq % BLOCK_SIZE
    phys_block = tl.load(block_tables_ptr + seq_idx * stride_bt_b + page_idx * stride_bt_blk)

    offs_d = tl.arange(0, HEAD_DIM)
    kv_offset = phys_block * stride_kb + in_page * stride_kt + kv_head * stride_kh + offs_d * stride_kd
    s_offset = phys_block * stride_ksb + in_page * stride_kst + kv_head * stride_ksh

    k_val = tl.load(k_cache_ptr + kv_offset).to(tl.float32) * tl.load(k_scale_ptr + s_offset).to(tl.float32)
    v_val = tl.load(v_cache_ptr + kv_offset).to(tl.float32) * tl.load(v_scale_ptr + s_offset).to(tl.float32)

    out_pos = seq_start + tok_in_seq
    out_offset = out_pos * stride_ok_n + kv_head * stride_ok_h + offs_d * stride_ok_d
    tl.store(k_out_ptr + out_offset, k_val.to(k_out_ptr.dtype.element_ty))
    tl.store(v_out_ptr + out_offset, v_val.to(v_out_ptr.dtype.element_ty))


def gather_dequant_kvcache_int8(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_k: int,
    total_k: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按需收集并反量化当前 Prefill 批次所需的活跃历史 KV Token。"""
    B = block_tables.size(0)
    _, block_size, H_kv, D = k_cache.shape
    k_out = torch.empty((total_k, H_kv, D), device=k_cache.device, dtype=out_dtype)
    v_out = torch.empty((total_k, H_kv, D), device=v_cache.device, dtype=out_dtype)

    grid = (B, max_seqlen_k, H_kv)
    gather_dequant_kvcache_int8_kernel[grid](
        k_cache, v_cache,
        k_scale, v_scale,
        block_tables, cu_seqlens_k,
        k_out, v_out,
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
        block_tables.stride(0), block_tables.stride(1),
        k_out.stride(0), k_out.stride(1), k_out.stride(2),
        BLOCK_SIZE=block_size,
        HEAD_DIM=D,
        num_warps=4,
    )
    return k_out, v_out
