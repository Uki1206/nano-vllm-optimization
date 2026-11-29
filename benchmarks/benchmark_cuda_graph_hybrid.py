import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
import random
import statistics
import subprocess
from time import perf_counter

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from nanovllm import LLM, SamplingParams


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


@dataclass
class ReqTrace:
    req_idx: int
    prompt_len: int
    arrival_s: float
    token_times_s: list[float] = field(default_factory=list)
    finish_s: float | None = None


def bench_pure_decode(model_path: str, batch_sizes=(1, 4, 8), prompt_len=256, decode_steps=40):
    """实验 A：纯 Decode 阶段对比 Eager / Graph(FlashAttn) / Graph(自研 Triton)。"""
    configs = [
        ("eager_flash_attn", dict(enforce_eager=True, decode_attn_backend="flash_attn")),
        ("graph_flash_attn", dict(enforce_eager=False, decode_attn_backend="flash_attn")),
        ("graph_triton", dict(enforce_eager=False, decode_attn_backend="triton")),
    ]
    results = {}
    print(f"\n=== Experiment A: Pure Decode (prompt={prompt_len}, steps={decode_steps}) ===")

    for name, kwargs in configs:
        llm = LLM(
            model_path,
            tensor_parallel_size=1,
            max_model_len=1024,
            max_num_batched_tokens=2048,
            max_num_seqs=16,
            gpu_memory_utilization=0.7,
            cache_eviction_policy="none",
            **kwargs,
        )
        try:
            tok_id = llm.tokenizer.encode("推理", add_special_tokens=False)[0]
            per_bs = {}
            for bs in batch_sizes:
                # 预热
                sp_warm = SamplingParams(temperature=0.6, max_tokens=6, ignore_eos=True)
                for i in range(bs):
                    llm.add_request([tok_id + i] + [tok_id] * (prompt_len - 1), sp_warm)
                while not llm.is_finished():
                    llm.step()

                # 正式测量
                sp = SamplingParams(temperature=0.6, max_tokens=decode_steps + 1, ignore_eos=True)
                for i in range(bs):
                    llm.add_request([tok_id + 100 + i] + [tok_id] * (prompt_len - 1), sp)
                while True:
                    _, nt = llm.step()
                    if nt < 0:
                        break

                step_ms = []
                torch.cuda.synchronize()
                t_start = perf_counter()
                while not llm.is_finished():
                    t0 = perf_counter()
                    _, nt = llm.step()
                    torch.cuda.synchronize()
                    t1 = perf_counter()
                    if nt < 0:
                        step_ms.append((t1 - t0) * 1000.0)
                total_s = perf_counter() - t_start
                tok_s = (len(step_ms) * bs) / total_s
                per_bs[str(bs)] = {
                    "tpot_p50_ms": round(percentile(step_ms, 50), 2),
                    "tpot_p95_ms": round(percentile(step_ms, 95), 2),
                    "tpot_mean_ms": round(statistics.mean(step_ms), 2),
                    "throughput_tok_s": round(tok_s, 2),
                }
                print(
                    f"  {name:18s} BS={bs:2d} | TPOT P50={per_bs[str(bs)]['tpot_p50_ms']:6.2f} ms | "
                    f"P95={per_bs[str(bs)]['tpot_p95_ms']:6.2f} ms | "
                    f"Throughput={per_bs[str(bs)]['throughput_tok_s']:7.1f} tok/s"
                )
            results[name] = per_bs
        finally:
            llm.exit()
            del llm
            gc.collect()
            torch.cuda.empty_cache()

    return results


def build_mixed_workload(tokenizer, num_requests: int, seed: int = 20261129):
    """
    构造长短混合并发负载：
    - 约 25% 为长 Prompt（896~1024 tokens，制造长 Prefill 压力）；
    - 约 75% 为中短 Prompt（128~256 tokens）；
    - 每个请求生成 24~32 个输出 Token，使用不同前缀 Token 避免缓存干扰（且引擎关闭缓存）。
    """
    rng = random.Random(seed)
    base_toks = [
        tokenizer.encode(w, add_special_tokens=False)[0]
        for w in ("推理", "系统", "算子", "调度", "显存", "延迟", "吞吐", "并发")
    ]
    workload = []
    for i in range(num_requests):
        is_long = (i % 4 == 2)
        prompt_len = rng.choice([896, 1024]) if is_long else rng.choice([128, 192, 256])
        output_len = 24 if is_long else 32
        prompt = [200 + i] + [base_toks[(i + j) % len(base_toks)] for j in range(prompt_len - 1)]
        workload.append((prompt, output_len))
    return workload


def bench_mixed_serving(model_path: str, concurrencies=(24, 48), max_active_batch: int = 8):
    """
    实验 B：多并发混合负载（Active Batch <= 8，Offered Concurrency = 24 / 48），
    在相同请求集上对比 5 种调度与执行路径。
    """
    strategies = [
        (
            "baseline_eager",
            dict(
                enforce_eager=True,
                scheduler_backend="baseline",
                decode_attn_backend="flash_attn",
            ),
        ),
        (
            "mixed_eager",
            dict(
                enforce_eager=True,
                scheduler_backend="mixed",
                decode_attn_backend="flash_attn",
            ),
        ),
        (
            "baseline_graph",
            dict(
                enforce_eager=False,
                scheduler_backend="baseline",
                decode_attn_backend="flash_attn",
            ),
        ),
        (
            "hybrid_graph_static",
            dict(
                enforce_eager=False,
                scheduler_backend="hybrid",
                decode_attn_backend="triton",
                prefill_budget_mode="fixed",
                min_prefill_budget=128,
                max_prefill_budget=1024,
                initial_prefill_budget=512,
            ),
        ),
        (
            "hybrid_graph_adaptive",
            dict(
                enforce_eager=False,
                scheduler_backend="hybrid",
                decode_attn_backend="triton",
                prefill_budget_mode="adaptive",
                min_prefill_budget=128,
                max_prefill_budget=1024,
                initial_prefill_budget=512,
                target_itl_ms=25.0,
                itl_ema_alpha=0.25,
            ),
        ),
    ]

    all_results = {}
    for num_reqs in concurrencies:
        print(f"\n=== Experiment B: Mixed Serving (Active Batch <= {max_active_batch}, Offered={num_reqs}) ===")
        per_strategy = {}
        for name, kwargs in strategies:
            llm = LLM(
                model_path,
                tensor_parallel_size=1,
                max_model_len=1280,
                max_num_batched_tokens=1024,
                max_num_seqs=max_active_batch,
                gpu_memory_utilization=0.7,
                cache_eviction_policy="none",
                **kwargs,
            )
            try:
                workload = build_mixed_workload(llm.tokenizer, num_requests=num_reqs, seed=20261129)

                # 预热 2 条短请求，触发首次 JIT 编译
                sp_w = SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True)
                llm.add_request(workload[0][0][:128], sp_w)
                llm.add_request(workload[1][0][:128], sp_w)
                while not llm.is_finished():
                    llm.step()

                torch.cuda.synchronize()
                t_bench_start = perf_counter()

                # 按微批交错提交（模拟真实持续到达流，避免所有请求第 0ms 同时堆进队列掩盖混合调度效果）
                # 首批先提交 6 条启动在线 Decode，之后每完成 1 步按节拍注入 1 条直至全部到达
                traces: dict[int, ReqTrace] = {}
                seq_objs = {}
                next_to_submit = 0

                def submit_one():
                    nonlocal next_to_submit
                    prompt, out_len = workload[next_to_submit]
                    sp = SamplingParams(temperature=0.6, max_tokens=out_len, ignore_eos=True)
                    now = perf_counter()
                    llm.add_request(prompt, sp)
                    seq = llm.scheduler.waiting[-1]
                    traces[seq.seq_id] = ReqTrace(next_to_submit, len(prompt), now)
                    seq_objs[seq.seq_id] = seq
                    next_to_submit += 1

                for _ in range(min(6, num_reqs)):
                    submit_one()

                step_idx = 0
                graph_steps = 0
                mixed_steps = 0
                while next_to_submit < num_reqs or not llm.is_finished():
                    if next_to_submit < num_reqs and step_idx > 0 and step_idx % 2 == 0:
                        submit_one()

                    prev_counts = {sid: s.num_completion_tokens for sid, s in seq_objs.items() if not s.is_finished}
                    llm.step()
                    torch.cuda.synchronize()
                    now = perf_counter()

                    stats = llm.last_step_stats or {}
                    if stats.get("decode_used_graph"):
                        graph_steps += 1
                    if stats.get("decode_tokens", 0) > 0 and stats.get("prefill_tokens", 0) > 0:
                        mixed_steps += 1

                    for sid, prev_c in prev_counts.items():
                        s = seq_objs[sid]
                        if s.num_completion_tokens > prev_c:
                            traces[sid].token_times_s.append(now)
                        if s.is_finished and traces[sid].finish_s is None:
                            traces[sid].finish_s = now

                    step_idx += 1

                total_wall_s = perf_counter() - t_bench_start

                ttfts_ms = []
                tpots_ms = []
                itls_ms = []
                total_out_tokens = 0
                for tr in traces.values():
                    assert len(tr.token_times_s) >= 2
                    ttfts_ms.append((tr.token_times_s[0] - tr.arrival_s) * 1000.0)
                    tpots_ms.append(
                        (tr.token_times_s[-1] - tr.token_times_s[0]) / (len(tr.token_times_s) - 1) * 1000.0
                    )
                    for j in range(1, len(tr.token_times_s)):
                        itls_ms.append((tr.token_times_s[j] - tr.token_times_s[j - 1]) * 1000.0)
                    total_out_tokens += len(tr.token_times_s)

                out_tok_s = total_out_tokens / total_wall_s
                req_s = num_reqs / total_wall_s
                preemptions = llm.scheduler.block_manager.metrics.preemption_count
                per_strategy[name] = {
                    "ttft_p50_ms": round(percentile(ttfts_ms, 50), 2),
                    "ttft_p95_ms": round(percentile(ttfts_ms, 95), 2),
                    "ttft_p99_ms": round(percentile(ttfts_ms, 99), 2),
                    "tpot_p50_ms": round(percentile(tpots_ms, 50), 2),
                    "tpot_p95_ms": round(percentile(tpots_ms, 95), 2),
                    "itl_p95_ms": round(percentile(itls_ms, 95), 2),
                    "itl_p99_ms": round(percentile(itls_ms, 99), 2),
                    "output_throughput_tok_s": round(out_tok_s, 2),
                    "request_throughput_req_s": round(req_s, 2),
                    "total_wall_s": round(total_wall_s, 3),
                    "preemptions": preemptions,
                    "steps": step_idx,
                    "graph_decode_steps": graph_steps,
                    "mixed_steps": mixed_steps,
                }
                r = per_strategy[name]
                print(
                    f"  {name:22s} | TTFT P50/P99={r['ttft_p50_ms']:6.1f}/{r['ttft_p99_ms']:6.1f} ms | "
                    f"ITL P95/P99={r['itl_p95_ms']:5.1f}/{r['itl_p99_ms']:5.1f} ms | "
                    f"TPOT P50={r['tpot_p50_ms']:5.1f} ms | "
                    f"Out={r['output_throughput_tok_s']:6.1f} tok/s | Wall={r['total_wall_s']:.2f}s"
                )
            finally:
                llm.exit()
                del llm
                gc.collect()
                torch.cuda.empty_cache()

        all_results[str(num_reqs)] = per_strategy
    return all_results


def main():
    parser = argparse.ArgumentParser(description="M2: Decode CUDA Graph + Triton Kernel + Hybrid Mixed Scheduling 基准")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[24, 48])
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
    with open(__file__, "rb") as f:
        script_hash = hashlib.sha256(f.read()).hexdigest()

    pure_decode = bench_pure_decode(args.model)
    mixed_serving = bench_mixed_serving(args.model, concurrencies=tuple(args.concurrencies))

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
        "pure_decode": pure_decode,
        "mixed_serving": mixed_serving,
    }
    res_dir = os.path.join(repo, "results")
    os.makedirs(res_dir, exist_ok=True)
    out_path = os.path.join(res_dir, datetime.now(timezone.utc).strftime("cuda_graph_hybrid_%Y%m%d_%H%M%S_%f.json"))
    with open(out_path, "x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存：{out_path}")


if __name__ == "__main__":
    main()
