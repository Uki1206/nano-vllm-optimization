import torch
import triton
import triton.language as tl


@triton.jit
def paged_attention_decode_kernel(
    q_ptr,              # [B, H_q, D]
    k_cache_ptr,        # [num_blocks, block_size, H_kv, D]
    v_cache_ptr,        # [num_blocks, block_size, H_kv, D]
    block_tables_ptr,   # [B, max_num_blocks]
    context_lens_ptr,   # [B]
    out_ptr,            # [B, H_q, D]
    scale,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kt, stride_kh, stride_kd,
    stride_vb, stride_vt, stride_vh, stride_vd,
    stride_bt_b, stride_bt_blk,
    stride_ob, stride_oh, stride_od,
    GQA_GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """
    Graph-safe GQA Decode PagedAttention Triton Kernel。

    并行划分：
    - Grid = (B, H_q)：每个 Triton Program 负责一个 (seq, q_head)，映射到
      kv_head = q_head // GQA_GROUP_SIZE，在小 Batch Decode（如 BS=1~8）下提供更充分的 SM 并发。
    - 沿着该请求的历史 KV 序列分块遍历（外层按 Paged Block 查 block_table，内层按 BLOCK_N 切片），
      在寄存器中完成 FP32 Online Softmax 归约，避免物化完整 Attention Score 矩阵。
    - Graph-safe 关键保证：
      1) 无任何 Host 同步或动态显存分配；
      2) 对 CUDA Graph Bucket 填充行（context_len <= 0）直接写零返回，不越界访问 block_table。
    """
    seq_idx = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // GQA_GROUP_SIZE

    seq_len = tl.load(context_lens_ptr + seq_idx)
    offs_d = tl.arange(0, HEAD_DIM)
    out_offsets = seq_idx * stride_ob + q_head * stride_oh + offs_d * stride_od

    # CUDA Graph Padding 行保护：context_lens == 0 时不读取 KV Cache，直接输出 0
    if seq_len <= 0:
        tl.store(out_ptr + out_offsets, tl.zeros([HEAD_DIM], dtype=tl.float32).to(out_ptr.dtype.element_ty))
        return

    # 一次性将当前 Query 向量 [HEAD_DIM] 加载到寄存器并升精度为 FP32
    q_offsets = seq_idx * stride_qb + q_head * stride_qh + offs_d * stride_qd
    q = tl.load(q_ptr + q_offsets).to(tl.float32)

    # Online Softmax 状态量（FP32 保证数值稳定）
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    num_pages = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_sub_tiles: tl.constexpr = BLOCK_SIZE // BLOCK_N
    offs_sub = tl.arange(0, BLOCK_N)

    for page_idx in range(0, num_pages):            # 外层循环：遍历该请求占用的所有逻辑页
        phys_block = tl.load(block_tables_ptr + seq_idx * stride_bt_b + page_idx * stride_bt_blk)
        page_token_base = page_idx * BLOCK_SIZE

        for sub_idx in range(0, num_sub_tiles):     # 内层循环：如果一个物理页较大（例如 BLOCK_SIZE = 128），一次性加载可能撑爆寄存器/SRAM，因此再切成更小的 BLOCK_N（默认 64）分批处理
            tile_in_page = sub_idx * BLOCK_N + offs_sub
            logical_pos = page_token_base + tile_in_page
            mask_n = logical_pos < seq_len    # 边界掩码：对于最后一页未填满的部分，mask_n 为 False，加载 K/V 时补 0.0，计算出的注意力分数 qk 设为 -inf（经过 exp 后权重变为 0），确保无效槽位不影响结果。

            # 加载 K tile: [BLOCK_N, HEAD_DIM]
            k_ptrs = (
                k_cache_ptr
                + phys_block * stride_kb
                + tile_in_page[:, None] * stride_kt
                + kv_head * stride_kh
                + offs_d[None, :] * stride_kd
            )
            k_tile = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

            # 计算缩放点积 QK^T / sqrt(d): [BLOCK_N]
            qk = tl.sum(k_tile * q[None, :], axis=1) * scale
            qk = tl.where(mask_n, qk, -float("inf"))

            # Online Softmax 更新
            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_n, tl.exp(qk - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            # 加载 V tile: [BLOCK_N, HEAD_DIM] 并累加输出
            v_ptrs = (
                v_cache_ptr
                + phys_block * stride_vb
                + tile_in_page[:, None] * stride_vt
                + kv_head * stride_vh
                + offs_d[None, :] * stride_vd
            )
            v_tile = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new
            l_i = l_new

    out = acc / l_i
    tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty))


def paged_attention_decode_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
    block_n: int = 64,
) -> torch.Tensor:
    """
    Graph-safe Triton GQA Decode PagedAttention 入口。

    Args:
        q: [B, H_q, D]（或 [B, 1, H_q, D]，自动兼容）
        k_cache: [num_blocks, block_size, H_kv, D]
        v_cache: [num_blocks, block_size, H_kv, D]
        block_tables: [B, max_num_blocks], int32
        context_lens: [B], int32
        scale: 1 / sqrt(D)
    Returns:
        out: 与 q 同形状的 Attention 输出张量
    """
    squeeze_seq_dim = False
    if q.ndim == 4:
        assert q.size(1) == 1
        q = q.squeeze(1)
        squeeze_seq_dim = True

    B, H_q, D = q.shape
    _, block_size, H_kv, D_k = k_cache.shape
    assert D == D_k, f"head_dim mismatch: q={D}, k_cache={D_k}"
    assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv})"
    assert block_size % block_n == 0, f"block_size ({block_size}) must be divisible by block_n ({block_n})"
    assert (D & (D - 1)) == 0, f"head_dim ({D}) must be power of 2 for Triton kernel"

    gqa_group_size = H_q // H_kv
    out = torch.empty_like(q)

    grid = (B, H_q)
    paged_attention_decode_kernel[grid](
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        out,
        scale,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        block_tables.stride(0), block_tables.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        GQA_GROUP_SIZE=gqa_group_size,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        HEAD_DIM=D,
        num_warps=4,
    )

    if squeeze_seq_dim:
        return out.unsqueeze(1)
    return out
