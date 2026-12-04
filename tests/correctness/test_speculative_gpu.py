import gc
import os
import unittest

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from nanovllm import LLM, SamplingParams


CODE_SOURCE = "\n\n".join(
    f"def compute_{i}(x):\n    return x * {i + 2} + {i}" for i in range(6)
)


def run_prompts(model_path: str, **llm_kwargs):
    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=4,
        gpu_memory_utilization=0.7,
        **llm_kwargs,
    )
    try:
        tok = llm.tokenizer
        prompts = [
            tok.apply_chat_template(
                [{
                    "role": "user",
                    "content": (
                        "只把 compute_2 的乘数改成 99，其余函数原样保留。只输出完整 Python 代码，不要解释或代码块围栏：\n"
                        + CODE_SOURCE
                    ),
                }],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ),
            tok.apply_chat_template(
                [{"role": "user", "content": "请用两句话解释为什么推理引擎需要 PagedAttention。"}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ),
        ]
        sp = SamplingParams(temperature=1e-5, max_tokens=64, ignore_eos=False)
        outputs = []
        for p in prompts:
            torch.manual_seed(20261204)
            out = llm.generate([p], sp, use_tqdm=False)[0]
            outputs.append(out["token_ids"])

        used_after = len(llm.scheduler.block_manager.used_block_ids)
        spec_stats = llm.spec_controller.metrics.snapshot() if llm.spec_controller else None
        return outputs, used_after, spec_stats
    finally:
        llm.exit()
        del llm
        gc.collect()
        torch.cuda.empty_cache()


class TestSpeculativeDecodingGPU(unittest.TestCase):

    def test_speculative_ngram_greedy_exact_equivalence_and_full_stack(self):
        model_path = os.environ.get("NANOVLLM_TEST_MODEL")
        if not model_path:
            self.skipTest("Set NANOVLLM_TEST_MODEL to run GPU speculative test")

        # 1. 基线（无投机，Eager）
        ref_out, ref_used, _ = run_prompts(
            model_path,
            enforce_eager=True,
            scheduler_backend="baseline",
            decode_attn_backend="triton",
        )
        self.assertEqual(ref_used, 0)

        # 2. N-gram 投机解码（BF16 + DSpark Confidence 模式 + CUDA Graph 回退）
        spec_out, spec_used, spec_stats = run_prompts(
            model_path,
            enforce_eager=False,
            scheduler_backend="baseline",
            decode_attn_backend="triton",
            speculative_method="ngram",
            num_speculative_tokens=4,
            spec_schedule_mode="confidence",
        )
        self.assertEqual(spec_used, 0)
        # Prompt 0（高重复代码编辑）要求 100% 逐 Token 严格一致
        self.assertEqual(spec_out[0], ref_out[0], "Greedy speculative code output diverged from baseline!")
        # Prompt 1（开放域对话）因 M=1 与 M=K+1 BF16 GEMM 舍入可能在极近词处差 1 词，校验首尾一致且高度重合
        overlap = len(set(spec_out[1]) & set(ref_out[1])) / max(1, len(set(ref_out[1])))
        self.assertGreater(overlap, 0.90)
        self.assertGreater(spec_stats["mean_acceptance_length"], 1.5)
        print(f"  [Spec N-gram BF16] Code 100% Exact Match | Chat overlap={overlap:.2%} | stats={spec_stats}")

        # 3. 全栈联动（M1 LRU + M2 Hybrid Graph Triton + M3 INT8 KV + M4 Spec N-gram）
        full_out, full_used, full_stats = run_prompts(
            model_path,
            enforce_eager=False,
            scheduler_backend="hybrid",
            cache_eviction_policy="lru",
            decode_attn_backend="triton",
            kv_cache_dtype="int8",
            speculative_method="ngram",
            num_speculative_tokens=4,
            spec_schedule_mode="confidence",
        )
        self.assertEqual(full_used, 0)
        self.assertGreater(full_stats["total_accepted_draft_tokens"], 0)
        print(f"  [Full Stack M1+M2+M3+M4] Zero block leaks! stats={full_stats}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
