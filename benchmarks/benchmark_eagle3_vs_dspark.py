"""
EAGLE-3 vs DeepSeek DSpark 同靶点（Qwen/Qwen3-4B）正面对比压测脚本。

复用 benchmarks/benchmark_dspark_a100.py 完全相同的提示词集、生成长度与口径，评测：
1. EAGLE-3 (AngelSlim/Qwen3-4B_eagle3, 1-layer AR, 0.44 GB, 32K d2t):
   - 分域（Code / Math / Chat）BS=1: Fixed K=5, Fixed K=7, Confidence Cumprod 0.35（含校准 ECE/AUROC）
   - 并发扩展 BS = 1 / 4 / 8 / 16: Fixed K=5, Fixed K=7, Load-Aware 熔断
   - M1+M2+M3+EAGLE-3 全栈组合零泄漏验证
2. 纯 Draft-Step 算子级微基准（同 GPU、同 ctx_len=128/512/1024）：
   - 对比 EAGLE-3（K=5/7 步串行单层自回归）vs DSpark（单步 5 层并行块扩散 + VanillaMarkov）的
     单次起草时延（ms）与常驻显存占用（MB）。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from time import perf_counter

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from benchmarks.benchmark_dspark_a100 import (
    CHAT_PROMPTS,
    CODE_PROMPTS,
    MATH_PROMPTS,
    _cleanup_cuda,
    _format_prompts,
    run_single_batch_config,
)
from nanovllm.experimental.speculative.dspark_model import Qwen3DSparkDraftModel
from nanovllm.experimental.speculative.eagle3_model import Eagle3DraftModel


def benchmark_draft_micro(
    eagle3_dir: str,
    dspark_dir: str,
    vocab_size: int = 151936,
    hidden_size: int = 2560,
    iters: int = 30,
) -> dict:
    """隔离测量 EAGLE-3（K 步自回归）vs DSpark（1 步并行块扩散）的纯 Draft 起草耗时与权重显存。"""
    print("\n[Microbenchmark] Comparing pure Draft-Step latency & VRAM: EAGLE-3 vs DSpark ...")
    results: dict = {}

    # 1. EAGLE-3 microbenchmark
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    e3 = Eagle3DraftModel.from_pretrained(eagle3_dir, num_target_layers=36, device="cuda")
    e3_weight_mb = round((torch.cuda.memory_allocated() - mem_before) / (1024**2), 2)
    dummy_embed = torch.randn(vocab_size, hidden_size, device="cuda", dtype=torch.bfloat16)
    e3.bind_target_embed_weight(dummy_embed)

    e3_lat: dict = {}
    for ctx_len in (128, 512, 1024):
        past_k = torch.randn(1, 8, ctx_len - 1, 128, device="cuda", dtype=torch.bfloat16)
        past_v = torch.randn(1, 8, ctx_len - 1, 128, device="cuda", dtype=torch.bfloat16)
        pending_h = torch.randn(1, 1, hidden_size, device="cuda", dtype=torch.bfloat16)
        tok0 = torch.tensor([[100]], dtype=torch.long, device="cuda")
        pos0 = torch.tensor([[ctx_len - 1]], dtype=torch.long, device="cuda")

        for k_draft in (5, 7):
            # warmup
            for _ in range(5):
                cur_h, spec_kv = e3.forward_step(tok0, pending_h, pos0, past_kv=(past_k, past_v))
                tid, _, _ = e3.sample_next_token(cur_h, 0.0)
                for s in range(1, k_draft):
                    cur_h, spec_kv = e3.forward_step(
                        torch.tensor([[tid]], dtype=torch.long, device="cuda"),
                        cur_h,
                        torch.tensor([[ctx_len + s - 1]], dtype=torch.long, device="cuda"),
                        past_kv=spec_kv,
                    )
                    tid, _, _ = e3.sample_next_token(cur_h, 0.0)

            torch.cuda.synchronize()
            t0 = perf_counter()
            for _ in range(iters):
                cur_h, spec_kv = e3.forward_step(tok0, pending_h, pos0, past_kv=(past_k, past_v))
                tid, _, _ = e3.sample_next_token(cur_h, 0.0)
                for s in range(1, k_draft):
                    cur_h, spec_kv = e3.forward_step(
                        torch.tensor([[tid]], dtype=torch.long, device="cuda"),
                        cur_h,
                        torch.tensor([[ctx_len + s - 1]], dtype=torch.long, device="cuda"),
                        past_kv=spec_kv,
                    )
                    tid, _, _ = e3.sample_next_token(cur_h, 0.0)
            torch.cuda.synchronize()
            ms = (perf_counter() - t0) * 1000.0 / iters
            e3_lat[f"ctx{ctx_len}_k{k_draft}_ms"] = round(ms, 3)

    results["eagle3"] = {"weight_vram_mb": e3_weight_mb, "latency": e3_lat}
    del e3, dummy_embed
    _cleanup_cuda()

    # 2. DSpark microbenchmark
    mem_before = torch.cuda.memory_allocated()
    ds = Qwen3DSparkDraftModel.from_pretrained(dspark_dir, device="cuda")
    ds_weight_mb = round((torch.cuda.memory_allocated() - mem_before) / (1024**2), 2)

    ds_lat: dict = {}
    for ctx_len in (128, 512, 1024):
        past_kvs = [
            (
                torch.randn(1, 8, ctx_len - 1, 128, device="cuda", dtype=torch.bfloat16),
                torch.randn(1, 8, ctx_len - 1, 128, device="cuda", dtype=torch.bfloat16),
            )
            for _ in range(ds.config.num_hidden_layers)
        ]
        target_ctx = torch.randn(1, 1, hidden_size, device="cuda", dtype=torch.bfloat16)
        draft_ids = torch.full((1, ds.block_size), ds.mask_token_id, dtype=torch.long, device="cuda")
        draft_ids[0, 0] = 100

        for _ in range(5):
            bh, _ = ds.forward_draft_block(draft_ids, target_ctx, past_kvs, start=ctx_len)
            ds.sample_block(bh, anchor_token_id=100, temperature=0.0)

        torch.cuda.synchronize()
        t0 = perf_counter()
        for _ in range(iters):
            bh, _ = ds.forward_draft_block(draft_ids, target_ctx, past_kvs, start=ctx_len)
            ds.sample_block(bh, anchor_token_id=100, temperature=0.0)
        torch.cuda.synchronize()
        ms = (perf_counter() - t0) * 1000.0 / iters
        ds_lat[f"ctx{ctx_len}_k7_ms"] = round(ms, 3)

    results["dspark"] = {"weight_vram_mb": ds_weight_mb, "latency": ds_lat}
    del ds
    _cleanup_cuda()

    print(f"  Microbenchmark result: {json.dumps(results, indent=2)}")
    return results


def main():
    parser = argparse.ArgumentParser(description="EAGLE-3 vs DSpark Cloud Benchmark on Qwen3-4B")
    parser.add_argument("--target-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--eagle3-model", default="AngelSlim/Qwen3-4B_eagle3")
    parser.add_argument("--dspark-model", default="deepseek-ai/dspark_qwen3_4b_block7")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompts-per-domain", type=int, default=6)
    parser.add_argument("--gpu-util", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--output", default="results/eagle3_cloud_report.json")
    args = parser.parse_args()

    target_dir = (
        args.target_model
        if os.path.isdir(args.target_model)
        else snapshot_download(repo_id=args.target_model)
    )
    eagle3_dir = (
        args.eagle3_model
        if os.path.isdir(args.eagle3_model)
        else snapshot_download(repo_id=args.eagle3_model)
    )
    dspark_dir = (
        args.dspark_model
        if os.path.isdir(args.dspark_model)
        else snapshot_download(repo_id=args.dspark_model)
    )

    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== EAGLE-3 vs DSpark Benchmark on {gpu_name} ===")
    print(f"Target : {args.target_model}")
    print(f"EAGLE-3: {args.eagle3_model}")
    print(f"DSpark : {args.dspark_model}")

    report: dict = {
        "hardware": {
            "gpu": gpu_name,
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "torch": torch.__version__,
        },
        "models": {
            "target": args.target_model,
            "eagle3": args.eagle3_model,
            "dspark": args.dspark_model,
        },
        "params": {
            "max_tokens": args.max_tokens,
            "prompts_per_domain": args.prompts_per_domain,
            "temperature": 0.0,
        },
    }

    # 1. Pure Draft-Step Microbenchmark (EAGLE-3 vs DSpark)
    report["draft_microbenchmark"] = benchmark_draft_micro(eagle3_dir, dspark_dir)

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

    # 2. BS=1 分域评测（Baseline Graph + EAGLE-3 K=5 / K=7 / Conf 0.35）
    bs1_configs = {
        "baseline_graph": dict(**base_common, enforce_eager=False),
        "eagle3_fixed_k5": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="eagle3",
            spec_draft_model=eagle3_dir,
            num_speculative_tokens=5,
            spec_schedule_mode="fixed",
        ),
        "eagle3_fixed_k7": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="eagle3",
            spec_draft_model=eagle3_dir,
            num_speculative_tokens=7,
            spec_schedule_mode="fixed",
        ),
        "eagle3_conf_cumprod_035": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="eagle3",
            spec_draft_model=eagle3_dir,
            num_speculative_tokens=7,
            spec_schedule_mode="confidence",
            spec_confidence_mode="cumprod",
            spec_confidence_threshold=0.35,
            spec_load_slope=0.06,
            spec_ema_penalty=0.0,
            spec_max_batch_size=8,
        ),
    }

    domain_results: dict = {}
    ref_tokens: dict[str, list[list[int]]] = {}
    for cfg_name, cfg_kwargs in bs1_configs.items():
        print(f"\n[BS=1] Running {cfg_name} across code / math / chat ...")
        domain_results[cfg_name] = {}
        for dom_name, dom_prompts in domains.items():
            row, toks = run_single_batch_config(
                target_dir=target_dir,
                prompts=dom_prompts,
                max_tokens=args.max_tokens,
                temperature=0.0,
                llm_kwargs=cfg_kwargs,
                batch_size=1,
                track_calibration=(cfg_name == "eagle3_fixed_k7"),
            )
            if cfg_name == "baseline_graph":
                ref_tokens[dom_name] = toks
            elif dom_name in ref_tokens:
                exact = sum(1 for a, b in zip(toks, ref_tokens[dom_name]) if a == b)
                row["greedy_exact_match"] = f"{exact}/{len(toks)}"
            domain_results[cfg_name][dom_name] = row
            tau = row.get("spec_metrics", {}).get("mean_acceptance_length", 1.0)
            print(f"  {dom_name:5s}: {row['throughput_tok_s']:7.2f} tok/s | tau={tau:.2f}")
    report["bs1_by_domain"] = domain_results

    # 3. 并发扩展（BS = 1 / 4 / 8 / 16）
    mixed_pool = domains["code"] + domains["math"] + domains["chat"]
    scaling_prompts_16 = (mixed_pool * 2)[:16]
    scaling_configs = {
        "eagle3_fixed_k5": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="eagle3",
            spec_draft_model=eagle3_dir,
            num_speculative_tokens=5,
            spec_schedule_mode="fixed",
        ),
        "eagle3_fixed_k7": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="eagle3",
            spec_draft_model=eagle3_dir,
            num_speculative_tokens=7,
            spec_schedule_mode="fixed",
        ),
        "eagle3_conf_load_aware": dict(
            **base_common,
            enforce_eager=False,
            speculative_method="eagle3",
            spec_draft_model=eagle3_dir,
            num_speculative_tokens=7,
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
        print(f"\n[Scaling BS={bs}] Running EAGLE-3 ...")
        for cfg_name, cfg_kwargs in scaling_configs.items():
            row, _ = run_single_batch_config(
                target_dir=target_dir,
                prompts=prompts_bs,
                max_tokens=args.max_tokens,
                temperature=0.0,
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

    # 4. M1+M2+M3+EAGLE-3 全栈组合
    print("\n[Full Stack] Verifying M1 LRU + M2 Hybrid/Triton + M3 INT8 KV + EAGLE-3 ...")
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
            speculative_method="eagle3",
            spec_draft_model=eagle3_dir,
            num_speculative_tokens=5,
            spec_schedule_mode="confidence",
            spec_confidence_mode="cumprod",
            spec_confidence_threshold=0.35,
            spec_load_slope=0.06,
            spec_ema_penalty=0.0,
            spec_max_batch_size=8,
        ),
        batch_size=2,
    )
    report["full_stack_m1_m2_m3_eagle3"] = stack_row
    print(f"  Full Stack result: {stack_row}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved EAGLE-3 vs DSpark report to {args.output}")


if __name__ == "__main__":
    main()
