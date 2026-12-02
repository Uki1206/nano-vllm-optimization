import gc
import math
import os
import unittest

import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from nanovllm import LLM, SamplingParams
from nanovllm.experimental.quantization.kv_cache_int8 import (
    gather_dequant_kvcache_int8,
    paged_attention_decode_int8_triton,
    store_kvcache_int8,
)
from nanovllm.experimental.quantization.kv_scale import (
    compute_kv_quant_error,
    dequantize_kv_int8_ref,
    kv_bytes_per_token,
    quantize_kv_int8_ref,
)
from tests.correctness.test_paged_attention_decode import ref_paged_attention_decode


class TestINT8KVCacheKernels(unittest.TestCase):

    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.manual_seed(20261202)

    def test_kv_bytes_per_token_ratio(self):
        bf16_b = kv_bytes_per_token(28, 8, 128, 2, "auto")
        int8_b = kv_bytes_per_token(28, 8, 128, 2, "int8")
        self.assertEqual(bf16_b, 114688)
        self.assertEqual(int8_b, 58240)
        self.assertAlmostEqual(bf16_b / int8_b, 4096 / 2080, places=5)

    def test_store_kvcache_int8_matches_ref_and_handles_edge_cases(self):
        """验证非连续 QKV 切片、极值、全零向量以及 CUDA Graph slot=-1 保护。"""
        N, H_kv, D, num_blocks, block_size = 16, 8, 128, 4, 256
        # 模拟 QKV 合并投影后切出的非连续 k, v（stride(0) != H_kv * D）
        qkv = torch.randn(N, H_kv * 3, D, device="cuda", dtype=torch.bfloat16)
        k = qkv[:, :H_kv, :]
        v = qkv[:, H_kv : 2 * H_kv, :]

        # 注入极端离群值和全零 Token（验证不产生 NaN/Inf）
        k[0, 0, 0] = 85.0
        k[0, 0, 1] = -92.5
        k[1].zero_()
        v[1].zero_()

        k_cache = torch.full((num_blocks, block_size, H_kv, D), 77, device="cuda", dtype=torch.int8)
        v_cache = torch.full((num_blocks, block_size, H_kv, D), 77, device="cuda", dtype=torch.int8)
        k_scale = torch.zeros((num_blocks, block_size, H_kv), device="cuda", dtype=torch.float16)
        v_scale = torch.zeros((num_blocks, block_size, H_kv), device="cuda", dtype=torch.float16)

        slot_mapping = torch.tensor(
            [0, 1, 255, 256, 513, -1, 10, 11, 20, 300, 400, -1, 700, 800, 900, 1023],
            device="cuda",
            dtype=torch.int32,
        )

        store_kvcache_int8(k, v, k_cache, v_cache, k_scale, v_scale, slot_mapping)

        k_q_ref, k_s_ref = quantize_kv_int8_ref(k)
        v_q_ref, v_s_ref = quantize_kv_int8_ref(v)

        flat_kc = k_cache.view(-1, H_kv, D)
        flat_vc = v_cache.view(-1, H_kv, D)
        flat_ks = k_scale.view(-1, H_kv)
        flat_vs = v_scale.view(-1, H_kv)

        for i in range(N):
            slot = int(slot_mapping[i].item())
            if slot == -1:
                continue
            self.assertEqual((flat_ks[slot] - k_s_ref[i]).abs().max().item(), 0.0)
            self.assertEqual((flat_vs[slot] - v_s_ref[i]).abs().max().item(), 0.0)
            # 0.5 边界处 round-half-to-even 与 round-half-away-from-zero 最多差 1 个量化步长
            self.assertLessEqual((flat_kc[slot].int() - k_q_ref[i].int()).abs().max().item(), 1)
            self.assertLessEqual((flat_vc[slot].int() - v_q_ref[i].int()).abs().max().item(), 1)

            k_deq = dequantize_kv_int8_ref(flat_kc[slot], flat_ks[slot])
            self.assertFalse(torch.isnan(k_deq).any().item())
            if i == 0:
                # 注入了 92σ 极端离群值，验证仍保持 >32 dB SQNR 且余弦相似度 >0.9995
                err = compute_kv_quant_error(k[i], k_deq)
                self.assertGreater(err["sqnr_db"], 32.0)
                self.assertGreater(err["cosine_similarity"], 0.9995)
            elif i != 1:
                err = compute_kv_quant_error(k[i], k_deq)
                self.assertGreater(err["sqnr_db"], 40.0)
                self.assertGreater(err["cosine_similarity"], 0.9999)

        # 未写入的槽位必须保持原值 77，证明 slot == -1 未发生越界写
        self.assertEqual(flat_kc[500].int().min().item(), 77)
        self.assertEqual(flat_kc[500].int().max().item(), 77)

    def test_paged_attention_decode_int8_and_cuda_graph_replay(self):
        """验证 INT8 融合反量化 Decode Kernel 数值准确性与 CUDA Graph 静态回放安全性。"""
        max_bs, H_q, H_kv, D, block_size = 8, 16, 8, 128, 256
        max_blocks = 4
        num_blocks = 40
        scale = 1.0 / math.sqrt(D)

        k_fp = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=torch.bfloat16)
        v_fp = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=torch.bfloat16)
        k_i8, k_s = quantize_kv_int8_ref(k_fp)
        v_i8, v_s = quantize_kv_int8_ref(v_fp)
        k_deq = dequantize_kv_int8_ref(k_i8, k_s, out_dtype=torch.bfloat16)
        v_deq = dequantize_kv_int8_ref(v_i8, v_s, out_dtype=torch.bfloat16)

        # 静态 CUDA Graph Buffer
        q_buf = torch.zeros(max_bs, H_q, D, device="cuda", dtype=torch.bfloat16)
        bt_buf = torch.zeros(max_bs, max_blocks, device="cuda", dtype=torch.int32)
        ctx_buf = torch.zeros(max_bs, device="cuda", dtype=torch.int32)

        _ = paged_attention_decode_int8_triton(q_buf, k_i8, v_i8, k_s, v_s, bt_buf, ctx_buf, scale)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf = paged_attention_decode_int8_triton(q_buf, k_i8, v_i8, k_s, v_s, bt_buf, ctx_buf, scale)
        torch.cuda.synchronize()

        for ctx_list in ([1, 257, 600, 0, 0, 0, 0, 0], [17, 64, 255, 256, 257, 512, 769, 1024]):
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

            # 1) 对标反量化后的精确 Reference（验证 Kernel 计算本身零误差）
            ref_deq = ref_paged_attention_decode(q_new, k_deq, v_deq, bt_new, ctx_new, scale)
            diff_kernel = (out_buf.float() - ref_deq.float()).abs()
            self.assertLess(diff_kernel.max().item(), 2e-2)
            self.assertLess(diff_kernel.mean().item(), 2e-3)

            # 2) 对标未量化 BF16 Reference（验证 INT8 量化引入的 Attention 误差极小）
            ref_fp = ref_paged_attention_decode(q_new, k_fp, v_fp, bt_new, ctx_new, scale)
            diff_quant = (out_buf.float() - ref_fp.float()).abs()
            self.assertLess(diff_quant.mean().item(), 5e-3)

            # 3) Padding 行严格输出 0
            for b, L in enumerate(ctx_list):
                if L == 0:
                    self.assertEqual(out_buf[b].abs().max().item(), 0.0)

    def test_gather_dequant_kvcache_int8_matches_ref(self):
        """验证 Prefix Cache / Chunked Prefill 路径的按需反量化收集 Kernel。"""
        B, H_kv, D, block_size, num_blocks = 3, 8, 128, 256, 16
        seq_lens = [300, 512, 17]
        cu_seqlens_k = torch.tensor([0, 300, 812, 829], device="cuda", dtype=torch.int32)

        k_fp = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=torch.bfloat16)
        v_fp = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=torch.bfloat16)
        k_i8, k_s = quantize_kv_int8_ref(k_fp)
        v_i8, v_s = quantize_kv_int8_ref(v_fp)
        k_deq_all = dequantize_kv_int8_ref(k_i8, k_s, out_dtype=torch.bfloat16)
        v_deq_all = dequantize_kv_int8_ref(v_i8, v_s, out_dtype=torch.bfloat16)

        perm = torch.randperm(num_blocks, dtype=torch.int32, device="cuda")
        block_tables = torch.full((B, 2), -1, dtype=torch.int32, device="cuda")
        cursor = 0
        for b, L in enumerate(seq_lens):
            pages = (L + block_size - 1) // block_size
            block_tables[b, :pages] = perm[cursor : cursor + pages]
            cursor += pages

        k_out, v_out = gather_dequant_kvcache_int8(
            k_i8, v_i8, k_s, v_s, block_tables, cu_seqlens_k, max(seq_lens), sum(seq_lens), torch.bfloat16
        )

        # 构造参考拼接张量
        k_ref_parts, v_ref_parts = [], []
        for b, L in enumerate(seq_lens):
            pages = (L + block_size - 1) // block_size
            p = block_tables[b, :pages].long()
            k_ref_parts.append(k_deq_all[p].reshape(-1, H_kv, D)[:L])
            v_ref_parts.append(v_deq_all[p].reshape(-1, H_kv, D)[:L])
        k_ref = torch.cat(k_ref_parts, dim=0)
        v_ref = torch.cat(v_ref_parts, dim=0)

        self.assertEqual((k_out - k_ref).abs().max().item(), 0.0)
        self.assertEqual((v_out - v_ref).abs().max().item(), 0.0)


class TestINT8KVCacheEndToEndGPU(unittest.TestCase):

    def _run_e2e(self, model_path: str, kv_cache_dtype: str, teacher_tokens_1: list[int] | None = None, teacher_tokens_2: list[int] | None = None):
        llm = LLM(
            model_path,
            enforce_eager=False,
            scheduler_backend="hybrid",
            cache_eviction_policy="lru",
            decode_attn_backend="triton",
            kv_cache_dtype=kv_cache_dtype,
            kv_cache_budget_mb=512.0,
            prefill_budget_mode="fixed",
            initial_prefill_budget=256,
            tensor_parallel_size=1,
            max_model_len=1024,
            max_num_batched_tokens=1024,
            max_num_seqs=8,
            gpu_memory_utilization=0.75,
        )
        try:
            num_blocks = llm.model_runner.config.num_kvcache_blocks
            tok = llm.tokenizer
            shared_sys = "在现代大语言模型推理引擎中，PagedAttention 与 KV Cache 量化共同决定了显存受限环境下的最大并发度。" * 14
            prompt_1 = tok.apply_chat_template(
                [{"role": "user", "content": shared_sys + "\n请简述 PagedAttention 解决了什么问题？"}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            # prompt_2 复用 prompt_1 的前缀（同时验证 INT8 + Prefix Cache + Chunked Prefill！）
            prompt_2 = tok.apply_chat_template(
                [{"role": "user", "content": shared_sys + "\n请简述 INT8 KV 量化如何提升并发？"}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            sp = SamplingParams(temperature=1e-5, max_tokens=6, ignore_eos=True)

            captured_logits = {}
            orig_run = llm.model_runner.run_model
            current_tag = ["p1"]
            step_counter = [0]

            def spy_run(input_ids, positions, is_prefill):
                logits = orig_run(input_ids, positions, is_prefill)
                if not is_prefill:
                    captured_logits[f"{current_tag[0]}_decode_{step_counter[0]}"] = logits[0].detach().float().cpu()
                    step_counter[0] += 1
                return logits

            llm.model_runner.run_model = spy_run

            def run_one(prompt_text: str, tag: str, teacher: list[int] | None):
                current_tag[0] = tag
                step_counter[0] = 0
                llm.add_request(prompt_text, sp)
                seq = llm.scheduler.waiting[-1]
                while not llm.is_finished():
                    torch.manual_seed(20261202)
                    llm.step()
                    # Teacher-forced 门禁：用 BF16 参考 Token 保持每步输入上下文完全一致，测量真实量化 KL
                    if teacher is not None and not seq.is_finished and seq.num_completion_tokens > 0:
                        idx = seq.num_completion_tokens - 1
                        if idx < len(teacher):
                            seq.token_ids[-1] = teacher[idx]
                            seq.last_token = teacher[idx]
                return list(seq.completion_token_ids)

            out1 = run_one(prompt_1, "p1", teacher_tokens_1)
            out2 = run_one(prompt_2, "p2", teacher_tokens_2)

            llm.model_runner.run_model = orig_run
            metrics = llm.scheduler.block_manager.metrics.snapshot()
            used_after = len(llm.scheduler.block_manager.used_block_ids)
            return {
                "num_blocks": num_blocks,
                "seq1": out1,
                "seq2": out2,
                "logits": captured_logits,
                "reused_tokens": metrics["reused_tokens"],
                "used_after": used_after,
            }
        finally:
            llm.exit()
            del llm
            gc.collect()
            torch.cuda.empty_cache()

    def test_int8_capacity_and_logits_kl_quality_gate(self):
        model_path = os.environ.get("NANOVLLM_TEST_MODEL")
        if not model_path:
            self.skipTest("Set NANOVLLM_TEST_MODEL to run end-to-end INT8 KV test")

        bf16_res = self._run_e2e(model_path, "auto")
        int8_res = self._run_e2e(
            model_path,
            "int8",
            teacher_tokens_1=bf16_res["seq1"],
            teacher_tokens_2=bf16_res["seq2"],
        )

        # 1. 验证相同 512 MiB KV 预算下的物理块容量提升接近 1.97x
        ratio = int8_res["num_blocks"] / bf16_res["num_blocks"]
        print(f"  [Capacity @ 512 MiB] BF16={bf16_res['num_blocks']} blocks | INT8={int8_res['num_blocks']} blocks ({ratio:.2f}x)")
        self.assertGreaterEqual(ratio, 1.90)

        # 2. 验证 INT8 与 Prefix Cache LRU 联合生效且零块泄漏
        self.assertGreater(int8_res["reused_tokens"], 0)
        self.assertEqual(int8_res["used_after"], 0)

        # 3. 全词表 Logits 余弦相似度与 KL 散度门禁：
        #    - 每步 cos >= 0.995；
        #    - 新鲜 Prefill 后 Decode（p1）每步 KL < 0.01；
        #    - 含两跳 INT8 Prefix Cache 复用（p2）的全套平均 KL <= 0.02。
        kl_list = []
        cos_list = []
        for key in bf16_res["logits"]:
            ref = bf16_res["logits"][key]
            cand = int8_res["logits"][key]
            diff = (cand - ref).abs()
            cos = F.cosine_similarity(cand.unsqueeze(0), ref.unsqueeze(0)).item()
            kl = F.kl_div(F.log_softmax(cand, dim=-1), F.softmax(ref, dim=-1), reduction="sum").item()
            kl_list.append(kl)
            cos_list.append(cos)
            print(f"  [INT8 {key}] mean_abs={diff.mean():.5f} cos={cos:.6f} KL={kl:.6f}")
            self.assertGreater(cos, 0.995)
            if key.startswith("p1_"):
                self.assertLess(kl, 0.01)

        mean_kl = sum(kl_list) / len(kl_list)
        self.assertLessEqual(mean_kl, 0.02, f"mean KL too high: {mean_kl}")
        print(
            f"  [Summary] steps={len(kl_list)} | min_cos={min(cos_list):.6f} | "
            f"mean_KL={mean_kl:.6f} | max_KL={max(kl_list):.6f} | reused={int8_res['reused_tokens']} tok"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
