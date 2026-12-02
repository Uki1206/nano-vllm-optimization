import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
from time import perf_counter

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from nanovllm import LLM, SamplingParams
from nanovllm.experimental.quantization.kv_cache_int8 import paged_attention_decode_int8_triton
from nanovllm.experimental.quantization.kv_scale import kv_bytes_per_token, quantize_kv_int8_ref
from nanovllm.kernels.paged_attention_decode import paged_attention_decode_triton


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


def bench_kernel_micro():
    """实验 A：单算子微基准 — BF16 Triton Decode vs INT8 融合反量化 Triton Decode。"""
    def time_us(fn, warmup=20, iters=100):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters * 1000.0

    H_q, H_kv, D, block_size = 16, 8, 128, 256
    scale = 1.0 / math.sqrt(D)
    rows = []
    print("\n=== Experiment A: Decode Kernel Microbenchmark (BF16 Triton vs INT8 Fused-Dequant Triton) ===")
    for bs in (1, 4, 8):
        for ctx_len in (256, 512, 1024, 2048):
            pages = (ctx_len + block_size - 1) // block_size
            num_blocks = bs * pages + 2
            q = torch.randn(bs, H_q, D, device="cuda", dtype=torch.bfloat16)
            k_fp = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=torch.bfloat16)
            v_fp = torch.randn(num_blocks, block_size, H_kv, D, device="cuda", dtype=torch.bfloat16)
            k_i8, k_s = quantize_kv_int8_ref(k_fp)
            v_i8, v_s = quantize_kv_int8_ref(v_fp)
            bt = torch.arange(bs * pages, device="cuda", dtype=torch.int32).reshape(bs, pages)
            ctx = torch.full((bs,), ctx_len, device="cuda", dtype=torch.int32)

            t_bf16 = time_us(lambda: paged_attention_decode_triton(q, k_fp, v_fp, bt, ctx, scale))
            t_int8 = time_us(lambda: paged_attention_decode_int8_triton(q, k_i8, v_i8, k_s, v_s, bt, ctx, scale))
            speedup = t_bf16 / t_int8
            rows.append({
                "bs": bs,
                "ctx_len": ctx_len,
                "bf16_us": round(t_bf16, 2),
                "int8_us": round(t_int8, 2),
                "speedup": round(speedup, 3),
            })
            print(f"  BS={bs:2d} ctx={ctx_len:4d} | BF16={t_bf16:6.1f} us | INT8={t_int8:6.1f} us | Speedup={speedup:.2f}x")
            del q, k_fp, v_fp, k_i8, v_i8, k_s, v_s, bt, ctx
            torch.cuda.empty_cache()
    return rows


@dataclass
class ReqTrace:
    arrival_s: float
    token_times_s: list[float] = field(default_factory=list)


def bench_constrained_serving(
    model_path: str,
    kv_budget_mb: float = 1024.0,
    num_requests: int = 16,
    prompt_len: int = 1792,
    output_len: int = 64,
    max_num_seqs: int = 16,
):
    """
    实验 B：相同 KV Cache 显存预算（默认 1024 MiB）、长上下文高并发场景（16 条 1792+64 请求），
    对比 BF16 与 INT8 的 KV Token 容量、最大无抢占共驻并发数、抢占次数、TTFT P95 与总吞吐。
    """
    configs = [
        ("bf16_baseline_graph", dict(kv_cache_dtype="auto", scheduler_backend="baseline")),
        ("int8_baseline_graph", dict(kv_cache_dtype="int8", scheduler_backend="baseline")),
        ("bf16_hybrid_graph", dict(kv_cache_dtype="auto", scheduler_backend="hybrid", prefill_budget_mode="fixed", initial_prefill_budget=1024)),
        ("int8_hybrid_graph", dict(kv_cache_dtype="int8", scheduler_backend="hybrid", prefill_budget_mode="fixed", initial_prefill_budget=1024)),
    ]

    print(
        f"\n=== Experiment B: Constrained KV Budget Serving "
        f"(Budget={kv_budget_mb:.0f} MiB, Reqs={num_requests}, Prompt={prompt_len}, Out={output_len}) ==="
    )
    results = {}

    for label, kwargs in configs:
        llm = LLM(
            model_path,
            enforce_eager=False,
            decode_attn_backend="triton",
            cache_eviction_policy="none",
            kv_cache_budget_mb=kv_budget_mb,
            tensor_parallel_size=1,
            max_model_len=2048,
            max_num_batched_tokens=2048,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=0.75,
            **kwargs,
        )
        try:
            cfg = llm.model_runner.config
            hf = cfg.hf_config
            num_blocks = cfg.num_kvcache_blocks
            block_size = cfg.kvcache_block_size
            kv_token_capacity = num_blocks * block_size
            blocks_per_req = (prompt_len + output_len + block_size - 1) // block_size
            max_coresident = num_blocks // blocks_per_req
            bytes_per_tok = kv_bytes_per_token(
                hf.num_hidden_layers,
                hf.num_key_value_heads,
                getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads),
                hf.dtype.itemsize,
                cfg.kv_cache_dtype,
            )

            # 预热
            tok_id = llm.tokenizer.encode("推理", add_special_tokens=False)[0]
            sp_w = SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True)
            llm.add_request([tok_id] * 256, sp_w)
            while not llm.is_finished():
                llm.step()

            # 正式提交 num_requests 条不同前缀的长请求
            sp = SamplingParams(temperature=0.6, max_tokens=output_len, ignore_eos=True)
            traces: dict[int, ReqTrace] = {}
            seq_objs = {}

            torch.cuda.synchronize()
            t_start = perf_counter()
            for i in range(num_requests):
                prompt = [500 + i] + [tok_id + (j % 4) for j in range(prompt_len - 1)]
                llm.add_request(prompt, sp)
                seq = llm.scheduler.waiting[-1]
                traces[seq.seq_id] = ReqTrace(arrival_s=t_start)
                seq_objs[seq.seq_id] = seq

            max_active_running = 0
            while not llm.is_finished():
                prev_counts = {sid: s.num_completion_tokens for sid, s in seq_objs.items() if not s.is_finished}
                llm.step()
                torch.cuda.synchronize()
                now = perf_counter()
                max_active_running = max(max_active_running, len(llm.scheduler.running))
                for sid, prev_c in prev_counts.items():
                    s = seq_objs[sid]
                    if s.num_completion_tokens > prev_c:
                        traces[sid].token_times_s.append(now)

            total_wall_s = perf_counter() - t_start
            ttfts_ms = [(tr.token_times_s[0] - tr.arrival_s) * 1000.0 for tr in traces.values()]
            tpots_ms = [
                (tr.token_times_s[-1] - tr.token_times_s[0]) / (len(tr.token_times_s) - 1) * 1000.0
                for tr in traces.values()
            ]
            itls_ms = [
                (tr.token_times_s[j] - tr.token_times_s[j - 1]) * 1000.0
                for tr in traces.values()
                for j in range(1, len(tr.token_times_s))
            ]
            out_tok_s = (num_requests * output_len) / total_wall_s
            preemptions = llm.scheduler.block_manager.metrics.preemption_count

            results[label] = {
                "kv_cache_dtype": cfg.kv_cache_dtype,
                "bytes_per_token": bytes_per_tok,
                "num_kvcache_blocks": num_blocks,
                "kv_token_capacity": kv_token_capacity,
                "theoretical_max_coresident_reqs": max_coresident,
                "observed_max_running_reqs": max_active_running,
                "preemptions": preemptions,
                "ttft_p50_ms": round(percentile(ttfts_ms, 50), 1),
                "ttft_p95_ms": round(percentile(ttfts_ms, 95), 1),
                "ttft_p99_ms": round(percentile(ttfts_ms, 99), 1),
                "tpot_p50_ms": round(percentile(tpots_ms, 50), 2),
                "itl_p99_ms": round(percentile(itls_ms, 99), 2),
                "output_throughput_tok_s": round(out_tok_s, 2),
                "total_wall_s": round(total_wall_s, 3),
            }
            r = results[label]
            print(
                f"  {label:20s} | Blks={r['num_kvcache_blocks']:2d} ({r['kv_token_capacity']:5d} tok) | "
                f"MaxCoRes={r['theoretical_max_coresident_reqs']:2d} (Obs={r['observed_max_running_reqs']:2d}) | "
                f"Preempt={r['preemptions']:2d} | TTFT P50/P95={r['ttft_p50_ms']:6.1f}/{r['ttft_p95_ms']:6.1f} ms | "
                f"ITL P99={r['itl_p99_ms']:6.1f} ms | Out={r['output_throughput_tok_s']:6.1f} tok/s"
            )
        finally:
            llm.exit()
            del llm
            gc.collect()
            torch.cuda.empty_cache()

    return results


def bench_full_6gb_capacity(model_path: str):
    """实验 C：真实 RTX 3060 6GB（gpu_memory_utilization=0.75，无人工预算限制）全显存容量核查。"""
    out = {}
    print("\n=== Experiment C: Native 6GB VRAM KV Capacity (gpu_memory_utilization=0.75) ===")
    for dtype in ("auto", "int8"):
        llm = LLM(
            model_path,
            enforce_eager=False,
            decode_attn_backend="triton",
            kv_cache_dtype=dtype,
            tensor_parallel_size=1,
            max_model_len=2048,
            max_num_batched_tokens=2048,
            max_num_seqs=16,
            gpu_memory_utilization=0.75,
        )
        try:
            blks = llm.model_runner.config.num_kvcache_blocks
            toks = blks * llm.model_runner.config.kvcache_block_size
            out[dtype] = {"num_kvcache_blocks": blks, "kv_token_capacity": toks}
            print(f"  kv_cache_dtype={dtype:4s} | num_kvcache_blocks={blks:3d} | kv_token_capacity={toks:6d} tokens")
        finally:
            llm.exit()
            del llm
            gc.collect()
            torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser(description="M3: INT8 KV Cache 量化与融合反量化基准测试")
    parser.add_argument("--model", required=True)
    parser.add_argument("--kv-budget-mb", type=float, default=1024.0)
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--prompt-len", type=int, default=1792)
    parser.add_argument("--output-len", type=int, default=64)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
    with open(__file__, "rb") as f:
        script_hash = hashlib.sha256(f.read()).hexdigest()

    micro = bench_kernel_micro()
    serving = bench_constrained_serving(
        args.model,
        kv_budget_mb=args.kv_budget_mb,
        num_requests=args.num_requests,
        prompt_len=args.prompt_len,
        output_len=args.output_len,
    )
    native_cap = bench_full_6gb_capacity(args.model)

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
        "kernel_microbenchmark": micro,
        "constrained_serving": serving,
        "native_6gb_capacity": native_cap,
    }
    res_dir = os.path.join(repo, "results")
    os.makedirs(res_dir, exist_ok=True)
    out_path = os.path.join(res_dir, datetime.now(timezone.utc).strftime("int8_kv_cache_%Y%m%d_%H%M%S_%f.json"))
    with open(out_path, "x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存：{out_path}")


if __name__ == "__main__":
    main()
