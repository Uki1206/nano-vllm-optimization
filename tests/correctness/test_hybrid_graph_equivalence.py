import gc
import os
import unittest

import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from nanovllm import LLM, SamplingParams


def run_mixed_workload_with_logits(model_path: str, **llm_kwargs) -> tuple[list[list[int]], dict[str, torch.Tensor], dict]:
    """
    在给定引擎配置下运行真实语义混合负载（A/B 在线 Decode 时注入长 Prompt C），
    返回每个请求的生成 Token 列表、第 1 步 Decode 全词表 logits 与引擎统计。
    """
    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=8,
        gpu_memory_utilization=0.7,
        **llm_kwargs,
    )
    try:
        tok = llm.tokenizer
        prompt_a = tok.apply_chat_template(
            [{"role": "user", "content": "请用一句简短的话解释什么是操作系统中的虚拟内存。"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_b = tok.apply_chat_template(
            [{"role": "user", "content": "请写出快速排序的平均时间复杂度和最坏时间复杂度。"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        long_context = "在大型语言模型推理系统中，PagedAttention 通过将 KV Cache 按固定大小的物理块进行分页管理，有效消除显存碎片。" * 24
        prompt_c = tok.apply_chat_template(
            [{"role": "user", "content": long_context + "\n请用一句话总结上面这段话的核心意思。"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        sp_ab = SamplingParams(temperature=1e-5, max_tokens=10, ignore_eos=True)
        sp_c = SamplingParams(temperature=1e-5, max_tokens=6, ignore_eos=True)

        llm.add_request(prompt_a, sp_ab)
        seq_a = llm.scheduler.waiting[-1]
        llm.add_request(prompt_b, sp_ab)
        seq_b = llm.scheduler.waiting[-1]

        first_decode_logits: dict[str, torch.Tensor] = {}
        orig_run_model = llm.model_runner.run_model

        def spy_run_model(input_ids, positions, is_prefill):
            logits = orig_run_model(input_ids, positions, is_prefill)
            if not is_prefill and "a_decode0" not in first_decode_logits and logits.size(0) >= 2:
                first_decode_logits["a_decode0"] = logits[0].detach().float().cpu()
                first_decode_logits["b_decode0"] = logits[1].detach().float().cpu()
            return logits

        llm.model_runner.run_model = spy_run_model

        injected_c = False
        seq_c = None
        graph_decode_steps = 0
        hybrid_mixed_steps = 0

        while not llm.is_finished():
            if not injected_c and seq_a.num_completion_tokens >= 3:
                llm.add_request(prompt_c, sp_c)
                seq_c = llm.scheduler.waiting[-1]
                injected_c = True

            torch.manual_seed(20261129 + seq_a.num_completion_tokens)
            llm.step()
            stats = llm.last_step_stats or {}
            if stats.get("decode_used_graph"):
                graph_decode_steps += 1
            if stats.get("decode_tokens", 0) > 0 and stats.get("prefill_tokens", 0) > 0:
                hybrid_mixed_steps += 1

        # 解除闭包引用避免影响显存回收
        llm.model_runner.run_model = orig_run_model
        used_after = len(llm.scheduler.block_manager.used_block_ids)
        return (
            [seq_a.completion_token_ids, seq_b.completion_token_ids, seq_c.completion_token_ids],
            first_decode_logits,
            {
                "used_blocks_after": used_after,
                "graph_decode_steps": graph_decode_steps,
                "hybrid_mixed_steps": hybrid_mixed_steps,
            },
        )
    finally:
        llm.exit()
        del llm
        gc.collect()
        torch.cuda.empty_cache()


class TestHybridGraphEquivalenceGPU(unittest.TestCase):

    def _assert_logits_close(self, cand: dict[str, torch.Tensor], ref: dict[str, torch.Tensor], label: str):
        for key in ("a_decode0", "b_decode0"):
            diff = (cand[key] - ref[key]).abs()
            cos = F.cosine_similarity(cand[key].unsqueeze(0), ref[key].unsqueeze(0)).item()
            p_ref = F.softmax(ref[key], dim=-1)
            log_p_cand = F.log_softmax(cand[key], dim=-1)
            kl = F.kl_div(log_p_cand, p_ref, reduction="sum").item()
            print(f"  [{label} {key}] mean_abs={diff.mean():.5f} max_abs={diff.max():.5f} cos={cos:.6f} KL={kl:.6f}")
            self.assertGreater(cos, 0.999, f"{label} {key} cosine similarity too low: {cos}")
            self.assertLess(kl, 0.01, f"{label} {key} KL divergence too high: {kl}")

    def test_graph_triton_and_hybrid_match_eager_baseline(self):
        model_path = os.environ.get("NANOVLLM_TEST_MODEL")
        if not model_path:
            self.skipTest("Set NANOVLLM_TEST_MODEL to run GPU equivalence test")

        ref_tokens, ref_logits, ref_info = run_mixed_workload_with_logits(
            model_path,
            enforce_eager=True,
            scheduler_backend="baseline",
            decode_attn_backend="flash_attn",
        )
        self.assertEqual(ref_info["used_blocks_after"], 0)

        # 1. Baseline + CUDA Graph + 自研 Triton Decode Attention
        gtr_tokens, gtr_logits, gtr_info = run_mixed_workload_with_logits(
            model_path,
            enforce_eager=False,
            scheduler_backend="baseline",
            decode_attn_backend="triton",
            cache_eviction_policy="lru",
        )
        self.assertEqual(gtr_info["used_blocks_after"], 0)
        self._assert_logits_close(gtr_logits, ref_logits, "baseline_graph_triton")
        self.assertEqual(gtr_tokens, ref_tokens)

        # 2. Hybrid + CUDA Graph + 自研 Triton Decode Attention + Chunked Prefill (256)
        hyb_tokens, hyb_logits, hyb_info = run_mixed_workload_with_logits(
            model_path,
            enforce_eager=False,
            scheduler_backend="hybrid",
            decode_attn_backend="triton",
            cache_eviction_policy="lru",
            prefill_budget_mode="fixed",
            initial_prefill_budget=256,
        )
        self.assertEqual(hyb_info["used_blocks_after"], 0)
        self.assertGreater(hyb_info["graph_decode_steps"], 0)
        self.assertGreater(hyb_info["hybrid_mixed_steps"], 0)
        self._assert_logits_close(hyb_logits, ref_logits, "hybrid_graph_triton")
        self.assertEqual(hyb_tokens, ref_tokens)
        print(f"All 3 paths matched 100%! hybrid_stats={hyb_info}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
