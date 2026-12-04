import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
import subprocess
from time import perf_counter

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from nanovllm import LLM, SamplingParams


def build_prompts(tokenizer, task: str, count: int) -> list[str]:
    source = "\n\n".join(
        f"def scale_{i}(value):\n    return value * {i + 1}" for i in range(10)
    )
    chat_topics = [
        "解释推理服务为什么要同时关注吞吐与尾延迟",
        "说明 Prefix Cache 命中率很高但 TTFT 依然偏高的可能原因",
        "分析 KV Cache 量化在显存受限场景下的收益与精度权衡",
        "解释为什么投机解码在低并发下加速明显而在高并发下可能退化",
    ]
    prompts = []
    for i in range(count):
        if task == "code_edit":
            user_msg = (
                f"只把 scale_{i % 10} 的乘数改成 {100 + i}，其余函数保持不变。"
                "输出完整的 Python 文件，不要解释，也不要代码围栏。\n" + source
            )
        else:
            user_msg = f"问题 {i + 1}：请用两段简洁的话{chat_topics[i % len(chat_topics)]}。"
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    return prompts


def run_benchmark_case(
    model_path: str,
    task: str,
    batch_size: int,
    max_tokens: int,
    **llm_kwargs,
) -> dict:
    llm = LLM(
        model_path,
        tensor_parallel_size=1,
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=max(8, batch_size),
        gpu_memory_utilization=0.72,
        cache_eviction_policy="none",
        decode_attn_backend="triton",
        **llm_kwargs,
    )
    try:
        prompts = build_prompts(llm.tokenizer, task, count=batch_size)
        sp_warm = SamplingParams(temperature=1e-5, max_tokens=8, ignore_eos=True)
        llm.generate(prompts[:1], sp_warm, use_tqdm=False)
        if llm.spec_controller is not None:
            # 预热不计入正式指标
            from nanovllm.experimental.speculative.base import SpeculativeMetrics
            llm.spec_controller.metrics = SpeculativeMetrics()
            llm.spec_controller.verification_scheduler.ema_accept_rate = None

        sp = SamplingParams(temperature=1e-5, max_tokens=max_tokens, ignore_eos=True)
        torch.cuda.synchronize()
        t0 = perf_counter()
        outputs = llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed_s = perf_counter() - t0

        total_tokens = sum(len(o["token_ids"]) for o in outputs)
        tok_per_s = total_tokens / elapsed_s
        ms_per_tok = (elapsed_s * 1000.0) / (total_tokens / batch_size)
        spec_stats = llm.spec_controller.metrics.snapshot() if llm.spec_controller else None

        return {
            "task": task,
            "batch_size": batch_size,
            "total_output_tokens": total_tokens,
            "wall_s": round(elapsed_s, 3),
            "ms_per_output_token_per_req": round(ms_per_tok, 2),
            "throughput_tok_s": round(tok_per_s, 2),
            "spec_stats": spec_stats,
            "token_ids_list": [o["token_ids"] for o in outputs],
        }
    finally:
        llm.exit()
        del llm
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="M4: 投机解码（N-gram + DSpark 置信度截断）基准测试")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
    with open(__file__, "rb") as f:
        script_hash = hashlib.sha256(f.read()).hexdigest()

    # 1. 实验 A：Eager 同口径（隔离纯粹投机解码算法加速，code_edit vs chat, BS=1）
    print(f"\n=== Experiment A: Code Edit vs Chat (Eager Same-Path, BS=1, max_tokens={args.max_tokens}) ===")
    exp_a = {}
    for task in ("code_edit", "chat"):
        ref = run_benchmark_case(args.model, task, 1, args.max_tokens, enforce_eager=True)
        fixed = run_benchmark_case(
            args.model, task, 1, args.max_tokens,
            enforce_eager=True, speculative_method="ngram",
            num_speculative_tokens=4, spec_schedule_mode="fixed",
        )
        dspark = run_benchmark_case(
            args.model, task, 1, args.max_tokens,
            enforce_eager=True, speculative_method="ngram",
            num_speculative_tokens=4, spec_schedule_mode="confidence",
        )
        exact_fixed = (fixed["token_ids_list"] == ref["token_ids_list"])
        exact_dspark = (dspark["token_ids_list"] == ref["token_ids_list"])
        if task == "code_edit":
            assert exact_fixed and exact_dspark, f"Greedy mismatch on {task}!"

        for label, r, ex in [
            ("baseline_eager", ref, True),
            ("ngram_fixed", fixed, exact_fixed),
            ("ngram_dspark", dspark, exact_dspark),
        ]:
            r_clean = {k: v for k, v in r.items() if k != "token_ids_list"}
            r_clean["speedup_vs_baseline"] = round(r["throughput_tok_s"] / ref["throughput_tok_s"], 3)
            r_clean["greedy_exact_match"] = ex
            exp_a[f"{task}_{label}"] = r_clean
            st = r["spec_stats"]
            tau = st["mean_acceptance_length"] if st else 1.0
            acc = st["acceptance_rate"] * 100.0 if st else 0.0
            fb = st["fallback_decode_steps"] if st else 0
            print(
                f"  {task:9s} | {label:15s} | {r['throughput_tok_s']:6.1f} tok/s "
                f"({r_clean['speedup_vs_baseline']:.2f}x) | {r['ms_per_output_token_per_req']:5.2f} ms/tok | "
                f"tau={tau:.2f} | acc={acc:5.1f}% | fallback={fb}"
            )

    # 2. 实验 B：并发度扫描（BS = 1, 4, 8 on code_edit，CUDA Graph 启用：真实展示 Graph Decode vs Eager Verify 权衡与 DSpark 熔断）
    print(f"\n=== Experiment B: Concurrency Sweep with CUDA Graph (code_edit, BS=1/4/8, max_tokens={args.max_tokens}) ===")
    exp_b = {}
    for bs in (1, 4, 8):
        ref = run_benchmark_case(args.model, "code_edit", bs, args.max_tokens, enforce_eager=False)
        fixed = run_benchmark_case(
            args.model, "code_edit", bs, args.max_tokens,
            enforce_eager=False, speculative_method="ngram",
            num_speculative_tokens=4, spec_schedule_mode="fixed",
        )
        dspark = run_benchmark_case(
            args.model, "code_edit", bs, args.max_tokens,
            enforce_eager=False, speculative_method="ngram",
            num_speculative_tokens=4, spec_schedule_mode="confidence",
            spec_confidence_threshold=0.45, spec_load_slope=0.06, spec_max_batch_size=4,
        )
        for label, r in [("baseline_graph", ref), ("ngram_fixed", fixed), ("ngram_dspark", dspark)]:
            r_clean = {k: v for k, v in r.items() if k != "token_ids_list"}
            r_clean["speedup_vs_baseline"] = round(r["throughput_tok_s"] / ref["throughput_tok_s"], 3)
            exp_b[f"bs{bs}_{label}"] = r_clean
            st = r["spec_stats"]
            tau = st["mean_acceptance_length"] if st else 1.0
            trunc = st["total_truncated_tokens"] if st else 0
            fb = st["fallback_decode_steps"] if st else 0
            print(
                f"  BS={bs:2d} | {label:15s} | {r['throughput_tok_s']:6.1f} tok/s "
                f"({r_clean['speedup_vs_baseline']:.2f}x) | tau={tau:.2f} | "
                f"trunc={trunc:3d} | graph_fallback={fb:3d}"
            )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_worktree_dirty": bool(status),
        "benchmark_script_sha256": script_hash,
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
        },
        "model": args.model,
        "exp_a_eager_task_comparison": exp_a,
        "exp_b_graph_concurrency_sweep": exp_b,
    }
    res_dir = os.path.join(repo, "results")
    os.makedirs(res_dir, exist_ok=True)
    out_path = os.path.join(res_dir, datetime.now(timezone.utc).strftime("speculative_%Y%m%d_%H%M%S_%f.json"))
    with open(out_path, "x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存：{out_path}")


if __name__ == "__main__":
    main()
