# 投机解码核心引擎与 DSpark 风格负载感知验证实验报告

## 1. 设计目标与架构解耦

为使 `nano-vLLM` 具备工业级可扩展的投机解码能力（支持 M4 的 `NgramDrafter` 以及 M5 在 Colab A100 上的 `DraftModelDrafter` / `EAGLE-3`），本阶段在引擎内部构建了完整的**可插拔投机解码运行时**：

1. **统一草稿提案接口**（`nanovllm/experimental/speculative/base.py`）：`DraftProposal(token_ids, draft_probs, confidences)` 同时承载确定性草稿（N-gram）与概率草稿（Draft Model / EAGLE-3 / DSpark Confidence Head），并内置完整的 `SpeculativeMetrics`（区分投机验证步、熔断回退步、接受率、平均接受长度 $\tau$、截断 Token 数与回滚块数）。
2. **Target 并行验证路径**（`Context.return_all_logits` + `ParallelLMHead` + `ModelRunner.run_verify`）：突破原版 Prefill 只取每条序列最后 1 个 Token Hidden State 的限制，在单次前向中同时计算每个 Decode 请求全部 `K + 1` 个位置的 Logits，且天然兼容 M3 INT8 KV Cache 与 M1 Prefix Cache。
3. **数学无损接受-拒绝采样**（`nanovllm/experimental/speculative/rejection_sampler.py`）：同时实现 Greedy 精确验证与 Leviathan et al. Stochastic 修正残差分布采样 $p'(x) = \text{norm}(\max(0, p(x) - q(x)))$。
4. **Paged KV Cache 事务预留与原子回滚**（`BlockManager.allocate_extra_blocks` / `rollback_blocks` + `SpeculativeDecodeController`）：验证前按需预留额外物理块（若空闲块不足则自动收缩 `K` 防 OOM）；验证接受 $m$ 个草稿后，精确截断 `seq.token_ids` 至 $L + m$、回滚多余物理块至 $\lceil(L+m)/\text{block\_size}\rceil$、仅对已确认接受的完整块登记 Prefix Cache Hash，再追加 `bonus_token` 恢复与普通 Decode 100% 相同的状态不变量（使投机步与普通 CUDA Graph Decode 步可在任意步骤间无缝切换）。
5. **DSpark 风格置信度 + 负载感知验证截断**（`nanovllm/experimental/speculative/verification_scheduler.py`）：借鉴 DSpark 的 *Confidence-Scheduled Verification* 思想，计算累积存活概率 $S_j = \prod_{i=1}^{j} c_i$，结合并发 Batch Size 负载斜率与滑动窗口 EMA 接受率动态截断验证长度；当全批次草稿被截断为 0 或超过高并发阈值时，零开销快路径直接回退到 CUDA Graph Decode。

---

## 2. 正确性与分布无损门禁

1. **全套 38 项单元测试全绿**（新增 `tests/unit/test_speculative_decoding.py`）：
   - **20,000 次蒙特卡洛分布无损性检验**：故意构造与目标分布 $p$ 严重偏离的草稿分布 $q$，验证 Stochastic 接受-拒绝采样首 Token 边缘分布严格收敛于 $p$（最大偏差 `< 0.015`）。
   - **跨块边界 100+ 轮原子回滚压测**（`block_size=4`）：覆盖全拒绝、部分接受、全接受、草稿内提前触发 EOS 及 `baseline` / `lru` 双后端，每步校验 `BlockManager` 不变量，确认零块泄漏。
   - **DSpark 置信度与负载截断单测**：验证累积存活概率截断、随 Batch Size 抬升阈值、超并发熔断及低接受率 EMA 收紧。
2. **GPU 端到端与全栈联动门禁**（`tests/correctness/test_speculative_gpu.py`）：
   - `code_edit`（64 Token）：Greedy 输出与无投机基线 **100% 逐 Token 精确一致**，接受率 `93.5%`，$\tau = 3.69$。
   - **M1(LRU) + M2(Hybrid Graph Triton) + M3(INT8 KV) + M4(Spec N-gram)** 全栈同时开启运行通过，零显存块泄漏。

---

## 3. 性能基准实测（RTX 3060 Laptop 6 GiB, Qwen3-0.6B BF16, `max_tokens=128`）

### 3.1 实验 A：同路径 Eager 纯投机加速（`code_edit` vs `chat`, `BS=1`）

| 任务负载 | 配置 | 吞吐 (tok/s) | 相对基线加速比 | 延迟 (ms/tok) | 平均接受长度 $\tau$ | 接受率 | 回退步数 | Greedy 一致性 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `code_edit` | `baseline_eager` | 22.0 | 1.00× | 45.40 | 1.00 | — | 0 | — |
| **`code_edit`** | **`ngram_fixed (K=4)`** | **92.2** | **4.19×** | **10.84** | **4.23** | **82.9%** | 0 | **100%** |
| `code_edit` | `ngram_dspark` | 65.5 | 2.98× | 15.26 | 3.26 | 76.5% | 0 | 100% |
| `chat` | `baseline_eager` | 22.1 | 1.00× | 45.15 | 1.00 | — | 0 | — |
| `chat` | `ngram_fixed (K=4)` | 44.3 | 2.00× | 22.58 | 4.00 | 77.5% | 35 | — |
| `chat` | `ngram_dspark` | 42.2 | 1.91× | 23.70 | 3.17 | 81.8% | 35 | — |

### 3.2 实验 B：启用 CUDA Graph 下的并发度拐点扫描（`code_edit`, `BS=1 / 4 / 8`）

| Batch Size | `baseline_graph` | `ngram_fixed (K=4)` | **`ngram_dspark` (负载感知)** | 关键观察 |
| :---: | :---: | :---: | :---: | :--- |
| **BS = 1** | 135.2 tok/s (1.00×) | 93.0 tok/s (0.69×, $\tau=4.23$) | 66.8 tok/s (0.49×) | 0.6B 模型 Graph Decode 仅 ~8 ms，而 Eager Verify 约 ~40 ms（5× 启动鸿沟） |
| **BS = 4** | 187.8 tok/s (1.00×) | **313.2 tok/s (1.67×, $\tau=4.13$)** | **206.8 tok/s (1.10×, $\tau=2.57$)** | 并发摊薄启动开销，即使 Eager Verify 也显著反超 CUDA Graph |
| **BS = 8** | **941.2 tok/s (1.00×)** | 659.2 tok/s (0.70×, **-30% 退化**) | **905.4 tok/s (0.96×, 127 步熔断回退)** | **DSpark 高并发熔断自动切回 Graph，较定长投机挽回 `+37.3%` 吞吐！** |

---

## 4. 关键系统分析与向 M5 的自然过渡

1. **为什么 `BS=1` 下 0.6B 模型的 Eager Verify 跑不过 Graph Decode，而 `BS=4` 反超 `1.67×`？**  
   在 0.6B 小模型上，单步 GPU 计算极短，M2 已测得 Eager 与 CUDA Graph 存在约 `5×` 的 CPU Launch 鸿沟（~40 ms vs ~8 ms）。当 `K=4`（理论最大 $\tau \le 5$）且实际 $\tau = 4.23 < 5$ 时，`BS=1` 的纯验证加速尚不足以覆盖 Eager 启动差价；而在 `BS=4` 吞吐区间以及更大目标模型（如 M5 在 Colab A100 上的 `Qwen3-4B/8B`，GPU 权重访存远超 Launch 开销）上，投机解码的端到端收益会全面释放。若要在小模型 `BS=1` 下同样获得超额加速，生产引擎（如 vLLM V1）会进一步为常见 `(BS, K+1)` 验证形状录制专门的 **Verify CUDA Graph Bucket**。
2. **DSpark 负载感知熔断的价值**：  
   在 `BS=8` 高并发下，`ngram_fixed` 盲目走 Eager Verify 导致吞吐较 `baseline_graph` 暴跌 `30%`（`941.2 → 659.2 tok/s`）；而 `ngram_dspark` 检测到并发超过阈值后自动零开销熔断回退到 CUDA Graph（127 步全部命中 Graph），保住 `905.4 tok/s`（`96.2%` 基线峰值）。
3. **BF16 Batch-Invariance 观察**：  
   在开放域 `chat` 中，单 Token Decode 触发 cuBLAS `M=1` GEMV 核、并行验证触发 `M=K+1` GEMM 核，极个别 Top-1/Top-2 差值在 1 ULP 以内的中文虚词可能产生合法微调；而代码编辑等低熵任务 100% 逐 Token 严格一致。

---

## 5. 复现命令

```bash
export NANOVLLM_TEST_MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"

# 1. 全套单元测试（含 20,000 次蒙特卡洛分布无损检验 + 100 轮 KV 回滚压测）
PYTHONPATH=. python -m unittest discover -s tests/unit -v

# 2. GPU 端到端一致性与 M1+M2+M3+M4 全栈联动门禁
PYTHONPATH=. python tests/correctness/test_speculative_gpu.py

# 3. M4 性能基准（code_edit vs chat + BS=1/4/8 并发拐点扫描）
PYTHONPATH=. python benchmarks/benchmark_speculative.py --model "$NANOVLLM_TEST_MODEL" --max-tokens 128
```
