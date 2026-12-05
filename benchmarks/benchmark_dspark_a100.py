"""
M5 Real DeepSeek DSpark Benchmark on A100 (Qwen/Qwen3-4B + deepseek-ai/dspark_qwen3_4b_block7).

运行内容：
1. Target 中间层隐藏状态捕获正确性门禁（对比 HuggingFace output_hidden_states）；
2. 分域（Code / Math / Chat）BS=1 吞吐、平均接受长度 τ、截断率、Greedy 精确一致性、
   以及 DSpark Confidence Head 校准指标（ECE / AUROC / Brier，按位置 0..6）；
3. 并发扩展曲线（BS = 1 / 4 / 8 / 16）：对比 Baseline Graph vs DSpark Fixed K=7 vs
   DSpark Confidence+Load-Aware（展示高并发计算受限拐点与 CUDA Graph 自动熔断保护）；
4. 全栈组合验证（M1 LRU Prefix Cache + M2 Hybrid/Triton + M3 INT8 KV + M5 DSpark）。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from time import perf_counter

from huggingface_hub import snapshot_download
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanovllm import LLM, SamplingParams
from nanovllm.experimental.speculative.calibration import compute_confidence_calibration


CODE_PROMPTS = [
    "Write a clean, complete Python implementation of an LRU cache using a doubly linked list and hash map, including get, put, and unit tests:\n```python\n",
    "Implement a thread-safe bounded ring buffer in Python with push, pop, peek, and full docstrings:\n```python\n",
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq, returning both distances and reconstructed paths:\n```python\n",
    "Refactor the following Python binary search tree into a self-balancing AVL tree with insert, delete, and rotations:\n```python\nclass Node:\n    def __init__(self, key):\n        self.key = key\n        self.left = None\n        self.right = None\n        self.height = 1\n",
    "Write a Python Triton kernel or PyTorch module that implements fused RMSNorm with residual addition and verifies numerical accuracy:\n```python\n",
    "Implement a mini PagedAttention block allocator in Python supporting reference counting, prefix hashing, and LRU eviction:\n```python\n",
]

MATH_PROMPTS = [
    "Solve step by step: A train leaves Station A at 08:00 traveling at 90 km/h. Another train leaves Station B (450 km away) at 09:00 traveling toward Station A at 110 km/h. At what time do they meet, and how far from Station A?",
    "Solve step by step: Find all real solutions to x^3 - 6x^2 + 11x - 6 = 0 and verify each root by substitution.",
    "Solve step by step: A factory produces 240 widgets per hour on Machine A and 180 widgets per hour on Machine B. If Machine A runs for 3.5 hours and Machine B runs for 4.25 hours, and 4% of total widgets fail inspection, how many passing widgets remain?",
    "Solve step by step: Compute the sum of the first 25 terms of the arithmetic progression where the 3rd term is 11 and the 10th term is 39.",
    "Solve step by step: In a bag with 5 red balls, 4 blue balls, and 3 green balls, two balls are drawn without replacement. What is the exact probability that both balls have the same color?",
    "Solve step by step: A rectangle has perimeter 68 cm and area 280 cm^2. Find its length, width, and diagonal length.",
]

CHAT_PROMPTS = [
    "Explain clearly how FlashAttention reduces HBM memory reads and writes during attention computation using tiling and online softmax.",
    "Compare continuous batching and chunked prefill in modern LLM inference engines, focusing on TTFT and ITL tail latency trade-offs.",
    "Why does autoregressive LLM decoding shift from memory-bandwidth-bound at small batch sizes to compute-bound at large batch sizes? Explain using arithmetic intensity and the roofline model.",
    "Explain how speculative decoding preserves the exact target model output distribution through rejection sampling and residual distribution resampling.",
    "What are the main engineering challenges when combining prefix KV caching with feature-conditioned speculative draft models like EAGLE or DSpark?",
    "Summarize the trade-offs between per-tensor, per-channel, and per-token per-head INT8 quantization for KV caches in long-context LLM serving.",
]


def _format_prompts(tokenizer, raw_prompts: list[str], enable_thinking: bool = False) -> list[str]:
    formatted: list[str] = []
    for text in raw_prompts:
        messages = [{"role": "user", "content": text}]
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        formatted.append(prompt)
    return formatted


def _cleanup_cuda():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def run_capture_gate(target_dir: str, capture_layers: tuple[int, ...]) -> dict:
    print(f"[Gate] Checking Target capture_layers={capture_layers} against HuggingFace ...")
    tokenizer = AutoTokenizer.from_pretrained(target_dir)
    prompt_ids = tokenizer.encode("def fib(n):\n    if n <= 1:\n        return n\n")

    hf_model = AutoModelForCausalLM.from_pretrained(
        target_dir,
        torch_dtype=torch.bfloat16,
    ).to("cuda").eval()
    with torch.inference_mode():
        inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        hf_out = hf_model(input_ids=inp, output_hidden_states=True)
        hf_concat = torch.cat(
            [hf_out.hidden_states[lid + 1][0] for lid in capture_layers], dim=-1
        ).float().cpu()
    del hf_model
    _cleanup_cuda()

    llm = LLM(
        target_dir,
        enforce_eager=True,
        gpu_memory_utilization=0.80,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        max_model_len=2048,
        spec_capture_layers=capture_layers,
    )
    try:
        llm.add_request(list(prompt_ids), SamplingParams(temperature=1e-6, max_tokens=2))
        llm.step()
        nano_concat = llm.model_runner.last_captured_hidden[0].float().cpu()
    finally:
        llm.exit()
    _cleanup_cuda()

    cos = F.cosine_similarity(nano_concat, hf_concat, dim=-1)
    result = {
        "shape": list(nano_concat.shape),
        "min_cos": round(float(cos.min().item()), 6),
        "mean_cos": round(float(cos.mean().item()), 6),
        "mean_abs_err": round(float((nano_concat - hf_concat).abs().mean().item()), 6),
    }
    print(f"  Gate result: {result}")
    assert result["min_cos"] > 0.999, f"Capture gate failed: {result}"
    return result


def run_single_batch_config(
    target_dir: str,
    prompts: list[str],
    max_tokens: int,
    temperature: float,
    llm_kwargs: dict,
    batch_size: int = 1,
    track_calibration: bool = False,
) -> tuple[dict, list[list[int]]]:
    llm = LLM(target_dir, **llm_kwargs)
    eff_temp = max(float(temperature), 1e-6)
    try:
        sp = SamplingParams(temperature=eff_temp, max_tokens=max_tokens)
        # Warmup 1 short prompt
        llm.generate([prompts[0]], SamplingParams(temperature=eff_temp, max_tokens=16), use_tqdm=False)
        if llm.spec_controller is not None:
            from nanovllm.experimental.speculative.base import SpeculativeMetrics

            llm.spec_controller.metrics = SpeculativeMetrics()
            llm.spec_controller.verification_scheduler.ema_accept_rate = None
            if track_calibration:
                llm.spec_controller.enable_calibration_tracking(True)

        torch.cuda.synchronize()
        t0 = perf_counter()
        all_token_ids: list[list[int]] = []
        if batch_size == 1:
            for p in prompts:
                out = llm.generate([p], sp, use_tqdm=False)
                all_token_ids.append(out[0]["token_ids"])
        else:
            for i in range(0, len(prompts), batch_size):
                chunk = prompts[i : i + batch_size]
                outs = llm.generate(chunk, sp, use_tqdm=False)
                all_token_ids.extend(o["token_ids"] for o in outs)
        torch.cuda.synchronize()
        elapsed = perf_counter() - t0

        total_out_tokens = sum(len(toks) for toks in all_token_ids)
        row = {
            "num_prompts": len(prompts),
            "batch_size": batch_size,
            "total_output_tokens": total_out_tokens,
            "wall_time_s": round(elapsed, 4),
            "throughput_tok_s": round(total_out_tokens / max(elapsed, 1e-6), 2),
        }
        if llm.spec_controller is not None:
            row["spec_metrics"] = llm.spec_controller.metrics.snapshot()
            row["draft_active_leaks"] = getattr(llm.spec_controller.drafter, "active_seq_count", 0)
            if track_calibration and llm.spec_controller.calibration_records is not None:
                row["calibration"] = compute_confidence_calibration(
                    llm.spec_controller.calibration_records, num_bins=20
                )
        row["kv_free_blocks"] = len(llm.scheduler.block_manager.free_block_ids)
        row["kv_total_blocks"] = len(llm.scheduler.block_manager.blocks)
        return row, all_token_ids
    finally:
        llm.exit()
        _cleanup_cuda()


def main():
    parser = argparse.ArgumentParser(description="M5 DSpark A100 Benchmark")
    parser.add_argument("--target-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--draft-model", default="deepseek-ai/dspark_qwen3_4b_block7")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompts-per-domain", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--gpu-util", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--output", default="results/dspark_a100_report.json")
    parser.add_argument("--skip-gate", action="store_true")
    args = parser.parse_args()

    target_dir = (
        args.target_model
        if os.path.isdir(args.target_model)
        else snapshot_download(repo_id=args.target_model)
    )
    draft_dir = (
        args.draft_model
        if os.path.isdir(args.draft_model)
        else snapshot_download(repo_id=args.draft_model)
    )
    with open(os.path.join(draft_dir, "config.json"), "r", encoding="utf-8") as f:
        draft_cfg = json.load(f)
    capture_layers = tuple(int(x) for x in draft_cfg["target_layer_ids"])
    block_size = int(draft_cfg["block_size"])

    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== M5 DSpark Benchmark on {gpu_name} ===")
    print(f"Target: {args.target_model} ({target_dir})")
    print(f"Draft : {args.draft_model} (block_size={block_size}, layers={capture_layers})")

    report: dict = {
        "hardware": {
            "gpu": gpu_name,
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "torch": torch.__version__,
        },
        "models": {
            "target": args.target_model,
            "draft": args.draft_model,
            "block_size": block_size,
            "target_layer_ids": list(capture_layers),
        },
        "params": {
            "max_tokens": args.max_tokens,
            "prompts_per_domain": args.prompts_per_domain,
            "temperature": args.temperature,
        },
    }

    if not args.skip_gate:
        report["capture_gate"] = run_capture_gate(target_dir, capture_layers)

    tokenizer = AutoTokenizer.from_pretrained(target_dir)
    domains = {
        "code": _format_prompts(tokenizer, CODE_PROMPTS[: args.prompts_per_domain]),
        "math": _format_prompts(tokenizer, MATH_PROMPTS[: args.prompts_per_domain]),
        "chat": _format_prompts(tokenizer, CHAT_PROMPTS[: args.prompts_per_domain]),
    }

    base_common = dict(
        gpu_memory_utilization=args.gpu_util,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        max_model_len=args.max_model_len,
    )

    # ==================== 1. 分域 BS=1 评测 + Confidence Calibration ====================
    bs1_configs = {
        "baseline_eager": dict(**base_common, enforce_eager=True),
        "baseline_graph": dict(**base_common, enforce_eager=False),
        "ngram_conf": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="ngram",
            num_speculative_tokens=4,
            spec_schedule_mode="confidence",
        ),
        "dspark_fixed_k7": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="dspark",
            spec_draft_model=draft_dir,
            num_speculative_tokens=block_size,
            spec_schedule_mode="fixed",
        ),
        "dspark_conf_cumprod_035": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="dspark",
            spec_draft_model=draft_dir,
            num_speculative_tokens=block_size,
            spec_schedule_mode="confidence",
            spec_confidence_mode="cumprod",
            spec_confidence_threshold=0.35,
            spec_load_slope=0.06,
            spec_ema_penalty=0.0,
            spec_max_batch_size=8,
        ),
        "dspark_conf_perpos_050": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="dspark",
            spec_draft_model=draft_dir,
            num_speculative_tokens=block_size,
            spec_schedule_mode="confidence",
            spec_confidence_mode="per_pos",
            spec_confidence_threshold=0.50,
            spec_load_slope=0.06,
            spec_ema_penalty=0.0,
            spec_max_batch_size=8,
        ),
    }

    domain_results: dict = {}
    ref_tokens_by_domain: dict[str, list[list[int]]] = {}

    for cfg_name, cfg_kwargs in bs1_configs.items():
        print(f"\n[BS=1] Running {cfg_name} across code / math / chat ...")
        domain_results[cfg_name] = {}
        for dom_name, dom_prompts in domains.items():
            row, toks = run_single_batch_config(
                target_dir=target_dir,
                prompts=dom_prompts,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                llm_kwargs=cfg_kwargs,
                batch_size=1,
                track_calibration=(cfg_name == "dspark_fixed_k7"),
            )
            if cfg_name == "baseline_graph":
                ref_tokens_by_domain[dom_name] = toks
            elif dom_name in ref_tokens_by_domain and args.temperature <= 1e-4:
                exact = sum(1 for a, b in zip(toks, ref_tokens_by_domain[dom_name]) if a == b)
                row["greedy_exact_match"] = f"{exact}/{len(toks)}"
            domain_results[cfg_name][dom_name] = row
            tau = row.get("spec_metrics", {}).get("mean_acceptance_length", 1.0)
            print(f"  {dom_name:5s}: {row['throughput_tok_s']:7.2f} tok/s | tau={tau:.2f}")

    report["bs1_by_domain"] = domain_results

    # ==================== 2. 并发扩展与高并发熔断（BS = 1 / 4 / 8 / 16） ====================
    mixed_pool = domains["code"] + domains["math"] + domains["chat"]
    scaling_prompts_16 = (mixed_pool * 2)[:16]
    scaling_configs = {
        "baseline_graph": dict(**base_common, enforce_eager=False),
        "dspark_fixed_k7": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="dspark",
            spec_draft_model=draft_dir,
            num_speculative_tokens=block_size,
            spec_schedule_mode="fixed",
        ),
        "dspark_conf_load_aware": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="dspark",
            spec_draft_model=draft_dir,
            num_speculative_tokens=block_size,
            spec_schedule_mode="confidence",
            spec_confidence_mode="cumprod",
            spec_confidence_threshold=0.35,
            spec_load_slope=0.06,
            spec_ema_penalty=0.0,
            spec_max_batch_size=8,
        ),
    }

    scaling_results: dict = {}
    for bs in (1, 4, 8, 16):
        scaling_results[f"bs{bs}"] = {}
        prompts_bs = scaling_prompts_16[:bs]
        print(f"\n[Scaling BS={bs}] Running ...")
        for cfg_name, cfg_kwargs in scaling_configs.items():
            row, _ = run_single_batch_config(
                target_dir=target_dir,
                prompts=prompts_bs,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                llm_kwargs=cfg_kwargs,
                batch_size=bs,
                track_calibration=False,
            )
            scaling_results[f"bs{bs}"][cfg_name] = row
            sm = row.get("spec_metrics", {})
            print(
                f"  {cfg_name:24s}: {row['throughput_tok_s']:7.2f} tok/s | "
                f"tau={sm.get('mean_acceptance_length', 1.0):.2f} | "
                f"verify={sm.get('spec_verify_steps', 0)} | fallback={sm.get('fallback_decode_steps', 0)}"
            )

    report["concurrency_scaling"] = scaling_results

    # ==================== 3. M1+M2+M3+M5 全栈组合（Prefix Cache + Hybrid + INT8 + DSpark） ====================
    print("\n[Full Stack] Verifying M1 LRU Prefix Cache + M2 Hybrid/Triton + M3 INT8 KV + M5 DSpark ...")
    shared_sys = (
        "You are an expert AI systems engineer specializing in CUDA kernels, PagedAttention, "
        "and speculative decoding. Answer concisely with accurate technical details.\n" * 24
    )
    shared_prompts = _format_prompts(
        tokenizer,
        [
            shared_sys + "Question 1: Explain warp divergence in CUDA.",
            shared_sys + "Question 2: Explain bank conflicts in shared memory.",
            shared_sys + "Question 3: Explain Roofline arithmetic intensity.",
            shared_sys + "Question 4: Explain Online Softmax in FlashAttention.",
        ],
    )
    stack_row, _ = run_single_batch_config(
        target_dir=target_dir,
        prompts=shared_prompts,
        max_tokens=96,
        temperature=0.0,
        llm_kwargs=dict(
            **base_common,
            enforce_eager=False,
            scheduler_backend="hybrid",
            decode_attn_backend="triton",
            kv_cache_dtype="int8",
            cache_eviction_policy="lru",
            speculative_method="dspark",
            spec_draft_model=draft_dir,
            num_speculative_tokens=block_size,
            spec_schedule_mode="confidence",
            spec_confidence_mode="cumprod",
            spec_confidence_threshold=0.35,
            spec_load_slope=0.06,
            spec_ema_penalty=0.0,
            spec_max_batch_size=8,
        ),
        batch_size=2,
    )
    report["full_stack_m1_m2_m3_m5"] = stack_row
    print(f"  Full Stack result: {stack_row}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full benchmark report to {args.output}")


if __name__ == "__main__":
    main()
