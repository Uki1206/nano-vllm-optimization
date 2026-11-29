# Decode Profiling、Graph-safe Triton PagedAttention 与 Hybrid 混合调度实验报告

## 1. 问题定义与 Profiling 瓶颈定位

在 M1 实验中我们观察到，即使跳过 92.3% 的 Prefill 计算，Eager 模式下 Qwen3-0.6B 单次前向仍卡在 `~36 ms` 底噪；同时此前的 `UnifiedScheduler`（`mixed`）和 `BudgetedScheduler`（`budgeted`）因将 Decode 与 Prefill 打包进单次 `flash_attn_varlen_func`，被迫强制开启 `enforce_eager=True`，无法使用 CUDA Graph。

为量化真实瓶颈，首先使用 PyTorch Profiler 对 `Qwen3-0.6B`（RTX 3060 Laptop 6 GiB, `BS=8`, 5 步 Decode）进行剖析：

| 模式（BS=8, 5 步 Decode 合计） | Self CPU Total | Self CUDA Total | `cuLaunchKernel` 次数 | `cudaGraphLaunch` 次数 | 瓶颈定性 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Eager (`enforce_eager=True`)** | **300.56 ms** (`60.1 ms/step`) | **36.90 ms** (`7.38 ms/step`) | **1,450** (`290/step`) | 0 | **重度 CPU-Bound（GPU 利用率约 12%）** |
| **CUDA Graph (`enforce_eager=False`)** | **57.40 ms** (`-80.9%`) | 45.91 ms | **45** (`-96.9%`) | 5 | 消除 Python/TorchDynamo 派发，GPU 主导（GEMM ~77%, Attn ~13.5%） |

> **关键发现**：Eager Decode 下 CPU 耗时是 GPU 实际计算的 **8.1 倍**；主要消耗在每步 290 次 `cuLaunchKernel`、大量 `TorchDynamo Cache Lookup / CompiledFxGraph` 调度开销以及 `cudaStreamSynchronize`。

---

## 2. 核心工程实现

### 2.1 自研 Graph-safe GQA Decode PagedAttention Kernel（Triton）
- 实现文件：`nanovllm/kernels/paged_attention_decode.py`（通过 `Config.decode_attn_backend="triton"` 与默认 `"flash_attn"` 无侵入切换）。
- **设计要点**：
  1. **并行划分**：`grid = (B, H_q)`，每个 Triton Program 独立处理一个 `(seq, q_head)` 并映射 `kv_head = q_head // GQA_GROUP_SIZE`。在 RTX 3060（30 SMs）的小 Batch Decode（`BS=1~8, H_q=16`）下提供更充分的 SM 占用率，且无需 Split-KV 中间累加缓冲与二次 Combine Kernel。
  2. **分块 Online Softmax**：外层按 `block_table` 遍历非连续物理 KV Page（`block_size=256`），内层按 `BLOCK_N=64` 分片，全流程在寄存器中以 FP32 维护 `(m_i, l_i, acc)`，避免物化完整分数矩阵。
  3. **CUDA Graph 安全保证**：零 Host 同步、零动态显存分配；对 CUDA Graph Bucket 的 Padding 行（`context_lens <= 0`）直接写零返回，避免越界访问 `block_table`。同时修复了 `ModelRunner.run_model()` 中 `graph_vars["block_tables"]` 复用前未重置 `-1` 的隐患，以及 `ModelRunner.exit()` 显存释放问题。
  4. **为 M3 铺路**：该 Kernel 直接作为下一阶段 **INT8 KV Cache 算子内融合反量化** 的底层底座。

### 2.2 Hybrid 分组混合调度与执行（Decode Graph + Chunked Prefill Eager）
- 实现文件：`nanovllm/experimental/schedulers/hybrid_scheduler.py`、`nanovllm/engine/llm_engine.py`（`_step_hybrid`）、`nanovllm/engine/scheduler_factory.py`（注册 `"hybrid"`）。
- **设计要点**：
  - 同一 Engine Step 内将请求分为两组：
    1. **Decode 组（严格优先）**：走 `is_prefill=False`，直接命中已录制的 CUDA Graph Bucket（接入自研 Triton Decode Kernel），避免新到达的长 Prefill 阻塞在线流式输出。
    2. **Chunked Prefill 组（剩余槽位与 Budget 驱动）**：在存在在线 Decode 时，受 `PrefillBudgetController`（支持 `fixed` 与 `adaptive`）约束，走 `is_prefill=True` 变长 Eager 路径；系统空闲无 Decode 时自动放开至全局 `max_num_batched_tokens`。

---

## 3. 正确性与数值门禁

1. **单元测试**：全套 33 项单元测试全绿（新增 `tests/unit/test_hybrid_scheduler.py` 覆盖 Decode 严格优先、Chunk 切分、满槽位背压、自适应预算收缩与抢占不变量）。
2. **Kernel 数值与 CUDA Graph 回放测试**（`tests/correctness/test_paged_attention_decode.py`）：
   - 对比高精度 FP32 Reference 与官方 `flash_attn_with_kvcache`，覆盖 `BS=1/4/8`、非对齐长度（`1, 17, 63, 255, 256, 257, 513, 1024`）、随机打乱的 `block_table`、BF16/FP16 以及 CUDA Graph 录制 + 多次动态形状/Padding 回放，全部通过。
3. **端到端全词表 Logits & KL 门禁**（`tests/correctness/test_hybrid_graph_equivalence.py`）：
   - 真实语义混合负载（在线 Decode 期间注入长上下文 Chunked Prefill）下，对比 `baseline (eager, flash_attn)`：
     - `baseline (graph, triton)`：全词表 logits `mean_abs = 0.046~0.051`，**余弦相似度 `0.999958`**，**`KL <= 1e-6`**，逐 Token **100% 精确一致**。
     - `hybrid (graph, triton, chunk=256)`：全词表 logits `mean_abs = 0.046~0.051`，**余弦相似度 `0.999958`**，**`KL <= 1e-6`**，逐 Token **100% 精确一致**，结束时物理块泄漏为 `0`。

---

## 4. 性能测试结果（RTX 3060 Laptop 6 GiB, Qwen3-0.6B BF16）

### 4.1 单算子微基准：自研 Triton Decode Kernel vs 官方 `flash_attn_with_kvcache`

配置：`H_q=16, H_kv=8, head_dim=128, block_size=256, BF16`，CUDA Events 测量 100 次均值（μs）：

| Batch Size | Context Len | 自研 Triton (μs) | FlashAttn `with_kvcache` (μs) | 加速比 |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 256 | **47.8** | 154.5 | **3.23×** |
| 1 | 512 | **45.4** | 180.8 | **3.98×** |
| 1 | 1024 | **84.8** | 167.9 | **1.98×** |
| 4 | 512 | **44.9** | 173.2 | **3.85×** |
| 8 | 256 | **66.5** | 142.0 | **2.14×** |
| 8 | 512 | **65.9** | 174.1 | **2.64×** |
| 8 | 1024 | **151.0** | 276.1 | **1.83×** |

### 4.2 实验 A：纯 Decode 端到端性能（`prompt=256, steps=40`）

| Batch Size | `eager_flash_attn` TPOT P50 / P95 (吞吐) | `graph_flash_attn` TPOT P50 / P95 (吞吐) | **`graph_triton` TPOT P50 / P95 (吞吐)** | `graph_triton` 相对 Eager / FlashAttn Graph |
| :---: | :---: | :---: | :---: | :---: |
| **BS = 1** | 56.62 / 76.64 ms (17.1 tok/s) | 7.91 / 12.43 ms (112.2 tok/s) | **8.02 / 9.98 ms (121.2 tok/s)** | **7.09×** / **+8.0%** |
| **BS = 4** | 42.60 / 50.31 ms (90.6 tok/s) | 9.29 / 11.30 ms (422.4 tok/s) | **8.13 / 10.83 ms (459.9 tok/s)** | **5.08×** / **+8.9%** |
| **BS = 8** | 44.76 / 54.32 ms (174.8 tok/s) | 9.43 / 11.56 ms (830.9 tok/s) | **8.38 / 10.38 ms (917.1 tok/s)** | **5.25×** / **+10.4%** |

### 4.3 实验 B：多并发混合负载（`Active Batch <= 8`，短 Prompt `128~256` + 长 Prompt `896~1024`，关闭 Prefix Cache）

#### Offered Concurrency = 24
| 策略 | TTFT P50 / P99 (ms) | ITL P95 / P99 (ms) | TPOT P50 (ms) | Output Throughput | 总耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_eager` | 45.9 / 151.1 | 111.2 / 2237.2 | 104.7 | 128.9 tok/s | 5.59 s |
| `mixed_eager` (旧统一变长) | 49.9 / 143.9 | 149.4 / 154.3 | 101.0 | 158.1 tok/s | 4.55 s |
| `baseline_graph` (Prefill-First) | 42.5 / 143.0 | 64.3 / 721.2 | 36.3 | 372.9 tok/s | 1.93 s |
| **`hybrid_graph_static` (Chunk 512)** | 406.4 / 864.5 | **60.2 / 64.7** (`-91.0%`) | **18.9** (`-47.9%`) | **375.6 tok/s** | **1.92 s** |
| `hybrid_graph_adaptive` | 404.4 / 825.4 | 60.1 / 62.5 | 19.7 | 355.5 tok/s | 2.02 s |

#### Offered Concurrency = 48（高并发压力）
| 策略 | TTFT P50 / P99 (ms) | ITL P95 / P99 (ms) | TPOT P50 (ms) | Output Throughput | 总耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_eager` | 48.8 / 559.8 | 113.7 / 5128.0 | 192.9 | 124.7 tok/s | 11.55 s |
| `mixed_eager` (旧统一变长) | 59.9 / 2289.3 | 252.3 / 290.5 | 187.0 | 148.4 tok/s | 9.71 s |
| `baseline_graph` (Prefill-First) | 49.8 / 162.3 | 69.6 / 1633.5 | 64.9 | 349.3 tok/s | 4.12 s |
| **`hybrid_graph_static` (Chunk 512)** | 923.9 / 2085.8 | **59.3 / 64.2** (`-96.1%`) | **21.3** (`-67.2%`) | **341.7 tok/s** | 4.21 s |
| `hybrid_graph_adaptive` (`target=25ms`) | 982.3 / 3911.1 | 62.6 / 71.8 | 26.4 | 229.4 tok/s | 6.28 s |

---

## 5. Trade-off 与退化场景分析

1. **为什么自研单 Pass Triton Kernel 在中小上下文下比官方 `flash_attn_with_kvcache` 快？**  
   在 `BS=1~8, ctx=256~1024` 区间，官方 `flash_attn_with_kvcache` 触发 Split-KV 路径需要额外的中间累加缓冲与二次 Combine Kernel 发射；而我们的 `grid=(B, H_q)` 单 Pass Kernel 零中间缓冲、一次发射完成 Online Softmax，端到端 Decode 吞吐在 `BS=8` 上提升 `+10.4%`（`830.9 → 917.1 tok/s`）。  
   *边界局限*：在超长上下文（如 `ctx >= 4096` 且 `BS=1`）时，`B * H_q = 16` 不足以打满 GPU SM，此时 Split-KV 沿序列维度切分将具备更高并行度。
2. **`Hybrid Graph + Static 512` 相比 `baseline_graph` 与 `mixed_eager` 的核心权衡**：
   - 相比旧的 `mixed_eager`：保留了低 Decode 尾延迟优势，同时通过 Decode CUDA Graph 把有效吞吐拉高 **`2.30×～2.38×`**（`148.4 → 341.7 tok/s`）。
   - 相比 `baseline_graph`（Prefill-First）：在 `Offered=48` 几乎不损吞吐（`-2.2%`）的前提下，将在线用户的 **`ITL P99` 从 `1633.5 ms` 压低到 `64.2 ms`（`-96.1%`）**，`TPOT P50` 降低 **`67.2%`**；代价是由于严格保护 `Active Batch <= 8` 的 Decode 槽位，超额新请求会在等待队列排队，导致 TTFT 上升（典型的 **TTFT vs ITL/TPOT 权衡**）。
3. **为什么 `hybrid_graph_adaptive` 在 `Offered=48` 下出现吞吐退化（`341.7 → 229.4 tok/s`）？**  
   这是一个极具价值的真实反例：实验中设定的 `target_itl_ms = 25 ms` **低于单次 Eager Prefill 步约 `35~40 ms` 的固有 CPU Launch 底噪**。一旦混合步执行 Prefill，实测 ITL 必然升至 `~60 ms > 25 ms`，控制器便持续将 `prefill_budget` 收缩至下限 `128` Token。结果 1024-token 长 Prompt 被拆成 8 次独立 Eager Prefill，将 `~35 ms` 的固定启动开销放大了 8 倍，反而拉长了总耗时与 TTFT。  
   *工程启示*：在 Eager Prefill 架构下，Chunk 下限与 ITL 目标必须高于 `T_graph_decode + T_eager_launch_floor`，盲目缩窄 Chunk 会触发明显的启动开销放大效应。

---

## 6. 复现命令

```bash
export NANOVLLM_TEST_MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"

# 1. 全套单元测试（33 项）
PYTHONPATH=. python -m unittest discover -s tests/unit -v

# 2. Triton Decode Kernel 正确性与 CUDA Graph 回放测试
PYTHONPATH=. python tests/correctness/test_paged_attention_decode.py

# 3. 端到端全词表 Logits / KL 门禁测试
PYTHONPATH=. python tests/correctness/test_hybrid_graph_equivalence.py

# 4. 完整 M2 性能基准
PYTHONPATH=. python benchmarks/benchmark_cuda_graph_hybrid.py --model "$NANOVLLM_TEST_MODEL" --concurrencies 24 48
```
