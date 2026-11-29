import math
import unittest

import torch
from flash_attn import flash_attn_with_kvcache

from nanovllm.kernels.paged_attention_decode import paged_attention_decode_triton


def ref_paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """高精度 FP32 Reference，逐请求从非连续物理 Block 拼出历史 KV 并计算标准 Attention。"""
    B, H_q, D = q.shape
    _, block_size, H_kv, _ = k_cache.shape
    group_size = H_q // H_kv
    out = torch.zeros_like(q, dtype=torch.float32)

    for b in range(B):
        ctx_len = int(context_lens[b].item())
        if ctx_len <= 0:
            continue
        num_pages = (ctx_len + block_size - 1) // block_size
        pages = block_tables[b, :num_pages].long()
        k_seq = k_cache[pages].reshape(-1, H_kv, D)[:ctx_len].float()  # [L, H_kv, D]
        v_seq = v_cache[pages].reshape(-1, H_kv, D)[:ctx_len].float()  # [L, H_kv, D]
        if group_size > 1:
            k_seq = k_seq.repeat_interleave(group_size, dim=1)
            v_seq = v_seq.repeat_interleave(group_size, dim=1)

        # q[b]: [H_q, D], k_seq: [L, H_q, D]
        scores = torch.einsum("hd,lhd->hl", q[b].float(), k_seq) * scale
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.einsum("hl,lhd->hd", probs, v_seq)

    return out.to(q.dtype)


class TestPagedAttentionDecodeTriton(unittest.TestCase):

    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.manual_seed(20261129)

    def _run_case(self, batch_size: int, ctx_lens_list: list[int], dtype=torch.bfloat16,
                  H_q=16, H_kv=8, D=128, block_size=256):
        max_ctx = max(max(ctx_lens_list), 1)
        max_blocks_per_seq = (max_ctx + block_size - 1) // block_size
        num_blocks = batch_size * max_blocks_per_seq + 8

        q = torch.randn(batch_size, H_q, D, device="cuda", dtype=dtype)
        k_cache = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=dtype)
        v_cache = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=dtype)

        # 刻意打乱物理块映射，验证非连续 Paged Block Table 寻址
        perm = torch.randperm(num_blocks, dtype=torch.int32)
        block_tables = torch.full((batch_size, max_blocks_per_seq), -1, dtype=torch.int32)
        cursor = 0
        for b, L in enumerate(ctx_lens_list):
            pages = (L + block_size - 1) // block_size
            if pages > 0:
                block_tables[b, :pages] = perm[cursor : cursor + pages]
                cursor += pages
        block_tables = block_tables.cuda()
        context_lens = torch.tensor(ctx_lens_list, device="cuda", dtype=torch.int32)
        scale = 1.0 / math.sqrt(D)

        out_triton = paged_attention_decode_triton(
            q, k_cache, v_cache, block_tables, context_lens, scale
        )
        out_ref = ref_paged_attention_decode(
            q, k_cache, v_cache, block_tables, context_lens, scale
        )

        # 校验与 FP32 Reference 误差（BF16 精度下期望 max abs < 2e-2, mean abs < 2e-3）
        diff_ref = (out_triton.float() - out_ref.float()).abs()
        max_err = diff_ref.max().item()
        mean_err = diff_ref.mean().item()
        tol_max = 2e-2 if dtype == torch.bfloat16 else 5e-3
        tol_mean = 2e-3 if dtype == torch.bfloat16 else 5e-4
        self.assertLess(max_err, tol_max, f"max_err={max_err} vs ref for ctx={ctx_lens_list}")
        self.assertLess(mean_err, tol_mean, f"mean_err={mean_err} vs ref for ctx={ctx_lens_list}")

        # 对所有非空行，同时与官方 flash_attn_with_kvcache 对标
        if all(L > 0 for L in ctx_lens_list):
            out_fa = flash_attn_with_kvcache(
                q.unsqueeze(1), k_cache, v_cache,
                cache_seqlens=context_lens, block_table=block_tables,
                softmax_scale=scale, causal=True,
            ).squeeze(1)
            diff_fa = (out_triton.float() - out_fa.float()).abs()
            self.assertLess(diff_fa.max().item(), tol_max)
            self.assertLess(diff_fa.mean().item(), tol_mean)

        # 验证 padding 行（ctx_len == 0）输出严格为 0
        for b, L in enumerate(ctx_lens_list):
            if L == 0:
                self.assertEqual(out_triton[b].abs().max().item(), 0.0)

    def test_various_shapes_and_non_aligned_lengths(self):
        self._run_case(1, [1], dtype=torch.bfloat16)
        self._run_case(1, [17], dtype=torch.bfloat16)
        self._run_case(4, [1, 63, 256, 257], dtype=torch.bfloat16)
        self._run_case(8, [32, 128, 255, 256, 257, 512, 769, 1024], dtype=torch.bfloat16)
        self._run_case(4, [64, 300, 513, 800], dtype=torch.float16)

    def test_cuda_graph_padding_rows_and_replay_equivalence(self):
        """验证在 CUDA Graph 录制与多次 Replay（不同有效 batch / 长度 / padding=0）下完全安全且数值一致。"""
        max_bs = 8
        H_q, H_kv, D, block_size = 16, 8, 128, 256
        max_blocks = 4
        num_blocks = 48
        scale = 1.0 / math.sqrt(D)

        k_cache = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=torch.bfloat16)
        v_cache = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=torch.bfloat16)

        # 静态 Graph Buffer（模仿 ModelRunner.capture_cudagraph）
        q_buf = torch.zeros(max_bs, H_q, D, device="cuda", dtype=torch.bfloat16)
        bt_buf = torch.zeros(max_bs, max_blocks, device="cuda", dtype=torch.int32)
        ctx_buf = torch.zeros(max_bs, device="cuda", dtype=torch.int32)

        # Warmup 触发 Triton JIT 编译
        _ = paged_attention_decode_triton(q_buf, k_cache, v_cache, bt_buf, ctx_buf, scale)
        torch.cuda.synchronize()

        # 录制 CUDA Graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf = paged_attention_decode_triton(q_buf, k_cache, v_cache, bt_buf, ctx_buf, scale)
        torch.cuda.synchronize()

        # 连续两次不同动态输入 Replay（第 1 次有效 bs=3 + 5 个 padding 行；第 2 次满 bs=8）
        for ctx_list in ([19, 257, 600, 0, 0, 0, 0, 0], [1, 64, 255, 256, 257, 400, 700, 1024]):
            q_new = torch.randn_like(q_buf)
            bt_new = torch.zeros_like(bt_buf)
            perm = torch.randperm(num_blocks, dtype=torch.int32, device="cuda")
            cursor = 0
            for b, L in enumerate(ctx_list):
                pages = (L + block_size - 1) // block_size
                if pages > 0:
                    bt_new[b, :pages] = perm[cursor : cursor + pages]
                    cursor += pages
            ctx_new = torch.tensor(ctx_list, device="cuda", dtype=torch.int32)

            q_buf.copy_(q_new)
            bt_buf.copy_(bt_new)
            ctx_buf.copy_(ctx_new)
            g.replay()
            torch.cuda.synchronize()

            ref = ref_paged_attention_decode(q_new, k_cache, v_cache, bt_new, ctx_new, scale)
            diff = (out_buf.float() - ref.float()).abs()
            self.assertLess(diff.max().item(), 2e-2)
            self.assertLess(diff.mean().item(), 2e-3)
            for b, L in enumerate(ctx_list):
                if L == 0:
                    self.assertEqual(out_buf[b].abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
