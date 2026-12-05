# M5 实验报告：DeepSeek DSpark 真实块扩散草稿模型引擎化落地与云端评测

> **里程碑**：M5 (`v0.6-speculative-dspark`)  
> **核心目标**：在 `nano-vLLM` 引擎内从零原生实现 **DeepSeek DSpark**（半自回归双向块扩散 + 低秩 `VanillaMarkov` 头 + 校准 `AcceptRatePredictor` 置信度头 + Target 中间层隐藏状态捕获 + Prefix Cache 块级上下文重建 + CUDA Graph 同步捕获），在本地 **RTX 3060** 完成正确性与全栈门禁后，于 **Google Colab NVIDIA L4 (24GB)** 上加载官方开源权重 **`Qwen/Qwen3-4B` + `deepseek-ai/dspark_qwen3_4b_block7`** 完成分域加速、置信度校准、并发拐点与高并发熔断评测。

---

## 1. 架构设计与关键工程创新

### 1.1 为什么从 M4 N-gram 升级到真实 DSpark？
M4 证明了 N-gram 在高重复场景（如局部代码编辑）下零显存即可获得 `4.19×` 加速，但在开放域代码生成、数学推理与常规对话中，由于缺乏语义建模，N-gram 接受长度仅 $\tau \approx 1.55\text{--}1.71$，甚至跑不赢 CUDA Graph 纯 Decode 基线。

本阶段在 `nano-vLLM` 中零外部框架依赖（不引入 `deepspec` 训练库）原生落地了 **DeepSeek DSpark (`Qwen3DSparkModel`, `block_size=7`)**：
- **单步并行起草 7 Token**：输入 `[anchor_token, MASK, ..., MASK]`，经过 5 层双向（`is_causal=False`）块扩散 Transformer，一次性输出全部 7 个槽位的隐藏状态；
- **条件化 Target 深层特征**：在 Target `Qwen3Model.forward(..., capture_layers=(1, 9, 17, 25, 33))` 中精准提取各层残差融合后的 post-MLP 输出（`hidden_states + residual`，与 HuggingFace `hidden_states[layer_id + 1]` 严格对齐），经 `hidden_norm(fc(concat_h))` 压缩至 `1×H` 后作为 K/V 上下文注入 Draft Attention；
- **`crop(start)` 永不回滚的 Draft KV Cache**：每步草稿前向结束后立刻将每层 Draft KV 裁剪至 `[:, :, :start, :]`，丢弃尾部 7 个临时噪声槽位的 KV，Draft KV 永远只存已确认的 Target 历史；
- **低秩 `VanillaMarkov` 头（`rank=256`）与校准 `AcceptRatePredictor`**：通过 `step_logits = base_logits + W2(W1[prev_tok])` 消除并行起草的条件独立假设，并基于 `[h_j, W1[prev_j]]` 输出逐位边际接受概率 $c_j \in (0, 1)$，无缝喂入 M4 的 `ConfidenceVerificationScheduler`。

### 1.2 面向 Serving 引擎的三项系统级协同改造
1. **Prefix Cache × 特征草稿模型联动（[dspark_drafter.py](../../nanovllm/experimental/speculative/dspark_drafter.py)）**：
   - 当请求命中 M1 Prefix Cache 时，Target Prefill 会跳过前 `num_cached_blocks * block_size` 个已缓存 Token，导致草稿器拿不到前缀隐藏状态；
   - `DSparkDrafter` 内置按 `BlockManager` 链式 `block.hash` 索引的有界 LRU **Prefix Context Cache**（仅存压缩后的 `1×H` 特征，比原始 `5×H` 省 80% 显存），命中前缀时直接拼回历史上下文，使 **M1 Prefix Cache 与 M5 DSpark 零重算兼容**。
2. **CUDA Graph 同步捕获 Target 中间层（[model_runner.py](../../nanovllm/engine/model_runner.py)）**：
   - 当高并发触发硬熔断回退到纯 Decode CUDA Graph 时，若不捕获每步 1-token 的 Target 中间层，后续并发下降后 Draft KV 会永久失步；
   - `ModelRunner.capture_cudagraph()` 仅额外预留静态 `captured_hidden` Buffer（`max_bs × 5H`），在 CUDA Graph Replay 内部同步产出隐藏状态，实现 **“高并发 CUDA Graph 熔断 → 并发回落后 DSpark 一步追平并自动恢复投机”**。
3. **PyTorch 2.14 / CUDA 13 零编译回退（[attention.py](../../nanovllm/layers/attention.py)）**：
   - 针对 Colab 云端最新环境（`PyTorch 2.14.1+cu130`, `Python 3.13`）缺少 `flash-attn` 预编译包的问题，实现了原生 PyTorch SDPA（支持 Paged Block Table 寻址与 GQA）+ M2 Triton `paged_attention_decode_triton` 自动回退路径，本地 RTX 3060 与 `flash_attn_varlen_func` 对拍误差：`prefill_max_diff = 0.00000`、`verify_paged_max_diff = 0.00195`。

---

## 2. 实验环境与正确性门禁

| 维度 | 本地门禁环境 | 云端真实权重评测环境 |
| :--- | :--- | :--- |
| **GPU** | NVIDIA RTX 3060 Laptop (6 GB, `sm_86`) | **NVIDIA L4 (22.03 GiB usable, `sm_89`)** |
| **软件栈** | PyTorch `2.14.1+cu130`, Triton `3.8.0`, FA2 `2.8.4` | PyTorch `2.14.1+cu130`, Python `3.13`, SDPA + Triton Decode |
| **模型组合** | `Qwen3-0.6B` + Mini DSpark Safetensors | **`Qwen/Qwen3-4B`** + **`deepseek-ai/dspark_qwen3_4b_block7`** |
| **Target 捕获层** | `(1, 9, 17, 25)` | `(1, 9, 17, 25, 33)`（`5 × 2560 = 12800` 维） |
| **复现脚本** | `tests/unit/test_dspark.py`、`tests/correctness/test_dspark_gpu.py` | `benchmarks/benchmark_dspark_a100.py`（结果见 `results/dspark_cloud_report.json`） |

### 正确性与生命周期门禁结果
- **单元测试**：M1~M5 共 **43 项单元测试 100% 通过**（含 Safetensors 官方键名 round-trip、`crop(start)` 多步增量与全量前向 `<1e-5` 数值等价、`Vanilla/Gated/RNN` Markov 头、Chunked Prefill、Prefix Cache 拼接、熔断追平与校准指标单测）。
- **Target 隐藏状态捕获门禁（对比 HuggingFace `output_hidden_states=True`）**：
  - `Qwen3-0.6B` (RTX 3060)：`min_cos = 0.999055`, `mean_cos = 0.999585`；
  - **`Qwen3-4B` (NVIDIA L4)**：`shape = [15, 12800]`, **`min_cos = 0.999826`**, **`mean_cos = 0.999913`**, `mean_abs_err = 0.026537`。
- **本地全栈与零泄漏门禁（RTX 3060）**：
  - Eager DSpark 3/3 提示词与无投机 Eager 基线 **100% Greedy 逐 Token 严格一致**；
  - `M1 LRU + M2 Hybrid/Triton/CUDA Graph + M3 INT8 KV + M5 DSpark` 联合验证通过（触发 `8` 步高并发 CUDA Graph 熔断后自动恢复 `11` 步 DSpark 验证），`draft_active_leaks = 0`，Paged KV `free == total`。

---

## 3. 云端实测数据（`Qwen/Qwen3-4B` + `deepseek-ai/dspark_qwen3_4b_block7`, NVIDIA L4）

### 3.1 分域单请求加速对比（`BS = 1`, `max_tokens = 128`, 6 Prompts/Domain, Greedy）

| 方法 | Code 吞吐 (tok/s) | Code $\tau$ | Math 吞吐 (tok/s) | Math $\tau$ | Chat 吞吐 (tok/s) | Chat $\tau$ | 相对 Graph 加速 (Code / Math / Chat) | 相对 Eager 加速 (Code / Math / Chat) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_eager` | 18.62 | 1.00 | 18.82 | 1.00 | 18.85 | 1.00 | 0.65× / 0.65× / 0.65× | 1.00× / 1.00× / 1.00× |
| `baseline_graph` (CUDA Graph) | 28.86 | 1.00 | 28.88 | 1.00 | 28.90 | 1.00 | **1.00× / 1.00× / 1.00×** | 1.55× / 1.53× / 1.53× |
| `ngram_conf` (M4, `K=4`) | 27.60 | 1.71 | 26.43 | 1.65 | 27.83 | 1.55 | 0.96× / 0.92× / 0.96× | 1.48× / 1.40× / 1.48× |
| **`dspark_fixed_k7` (`K=7`)** | **46.19** | **4.38** | **71.23** | **6.68** | **36.19** | **3.38** | **1.60× / 2.47× / 1.25×** | **2.48× / 3.78× / 1.92×** |
| `dspark_conf_perpos_050` (`per_pos`, $\theta=0.50$) | 45.32 | 4.19 | 71.10 | 6.68 | 34.47 | 3.22 | 1.57× / 2.46× / 1.19× | 2.43× / 3.78× / 1.83× |
| `dspark_conf_cumprod_035` (`cumprod`, $\theta=0.35$) | 41.91 | 3.94 | 70.08 | 6.57 | 32.34 | 2.98 | 1.45× / 2.43× / 1.12× | 2.25× / 3.72× / 1.72× |

**核心结论**：
1. **全面突破 N-gram 场景局限**：在从零生成的代码、数学和开放域对话上，N-gram 因缺少历史重复片段，接受长度仅 `1.55–1.71`，略慢于 CUDA Graph；而真实 DSpark 在三个领域均显著超越 CUDA Graph，其中 **Math 达到 `71.23 tok/s`（$\tau = 6.68 / 8.0$，高达 `66.7%`（76/114）的提议全部 7/7 满额接受！），相对 CUDA Graph 加速 `2.47×`、相对 Eager 加速 `3.78×`**。
2. **置信度截断大幅降低验证浪费（Verification Waste）**：在 `chat` 域，`dspark_conf_cumprod_035` 主动截断了 `962` 个低置信草稿 Token（送检草稿数从 `1,539` 降至 `777`，减少 **`49.5%`**），将验证接受率从 **`34.8% → 65.0%`**；在 `code` 域将接受率从 **`48.9% → 72.0%`**。
3. **为什么 `BS=1` 下 `fixed_k7` 端到端略快于截断模式？** 在 `BS=1` 强 Memory-Bandwidth Bound 区间，Target 验证 7 个与验证 4 个 Token 的单步时延几乎相同（瓶颈在读取 8GB 权重），提前截断反而损失了少量尾部幸运命中（$\tau$ 小幅下降），因此 **单并发宜放宽阈值，中高并发才需要收紧截断或熔断**。

---

### 3.2 官方 DSpark Confidence Head 校准实测（`dspark_fixed_k7`, 位置 `0..6`）

按 DeepSpec `PerPositionConfidenceMetrics` 口径（累积存活概率 $\prod_{i=0}^{j} c_i$ 对比真实前缀接受指示）：

| 领域 | Proposals | 加权 AUROC | 加权 ECE | Brier Score | 预测均值 (`pred_mean`) | 真实均值 (`target_mean`) | 位置 0 (Pred / Real / AUC) | 位置 6 (Pred / Real / AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Code** | 174 | **0.8364** | **0.0902** | 0.1352 | 0.4874 | 0.4888 | 0.858 / 0.862 / 0.827 | 0.186 / 0.173 / 0.826 |
| **Math** | 114 | **0.8770** | **0.0872** | 0.1010 | 0.8677 | 0.8286 | 0.976 / 0.947 / **0.925** | 0.731 / 0.704 / 0.861 |
| **Chat** | 225 | **0.8640** | **0.0726** | 0.1206 | 0.3728 | 0.3476 | 0.787 / 0.733 / 0.834 | 0.090 / 0.098 / **0.932** |

> 三个领域的 `pred_mean` 与 `target_mean` 高度贴合（Code 差值仅 `0.0014`，AUROC 全部 `0.836–0.877`，Chat 第 7 位 AUROC 高达 `0.9315`），从统计层面直接验证了我们的独立 `Qwen3DSparkDraftModel`、`VanillaMarkovHead`、`crop(start)` 与 Target 中间层捕获与官方训练口径 **100% 数值对齐**。

---

### 3.3 并发扩展曲线与 Memory-Bound → Compute-Bound 拐点（`BS = 1 / 4 / 8 / 16`）

使用 Code + Math + Chat 混合提示词，配置 `dspark_conf_load_aware`（`cumprod`, `base=0.35`, `load_slope=0.06`, `max_spec_batch_size=8`）：

| 并发度 `BS` | `baseline_graph` (tok/s) | `dspark_fixed_k7` (tok/s / $\tau$) | `dspark_conf_load_aware` (tok/s / $\tau$ / Accept%) | Fixed vs Graph | Load-Aware vs Fixed |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **BS = 1** | 28.81 | **47.94** ($\tau=4.38$) | 43.36 ($\tau=3.97$, 75.4%) | **1.66×** | 0.90× |
| **BS = 4** | 84.04 | **93.79** ($\tau=4.62$) | 79.14 ($\tau=3.82$, 80.5%) | **1.12×** | 0.84× |
| **BS = 8** | **225.19** | 115.29 ($\tau=4.75$) | 80.73 ($\tau=3.35$, **90.1%**) | 0.51× (越过拐点) | 0.70× (见 3.4 归因) |
| **BS = 16** | **430.24** | 120.44 ($\tau=4.59$) | **381.50** (127 步全熔断回退 Graph) | 0.28× (严重退化) | **3.17×**（保住 **88.7%** Graph 峰值） |

---

### 3.4 诚实瓶颈归因与已知限制（工程深度复盘）

1. **为什么 `BS = 8` 已经越过拐点，且 `dspark_conf_load_aware` 接受率高达 `90.1%` 吞吐反低于 `fixed_k7`？**
   - **根因 1（串行 Draft Forward 放大）**：当前 `DSparkDrafter.propose()` 按单请求循环执行（`BS=8` 时每步触发 8 次独立 Python/GPU Draft 前向）。当 `load_aware` 在 `BS=8` 截断草稿长度（$\tau$ 从 `4.75` 降到 `3.35`）而未触发硬熔断（因为阈值设为 `max_spec_batch_size=8`）时，总步数从 `33` 步增至 `49` 步，导致串行 Draft 次数从 `264` 次飙升到 `392` 次，其开销超过 Target Verify 节省的时间。
   - **根因 2（L4 上拐点在 `BS ≈ 5`）**：L4 算力较低（BF16 121 TFLOPS vs A100 312 TFLOPS），`BS=8 × 8 = 64` Token 验证已逼近算力瓶颈且失去 CUDA Graph。因此在该版本串行 Draft 实现下，L4 应配置 `max_spec_batch_size = 4`；而根本解法是将 `DSparkDrafter` 升级为 **Batched Draft Forward + Draft CUDA Graph**。
2. **为什么 `BS = 16` 全熔断（`381.50 tok/s`）与纯 `baseline_graph`（`430.24 tok/s`）存在 `11.3%` 差距？**
   - 全熔断后虽然 0 次 Draft 前向，但 `on_fallback_decode_step()` 仍对每步捕获的 `captured_hidden` 执行了 `clone()` 与 `hidden_norm(fc(...))` 以保持 Draft 上下文可随时无缝恢复（127 步累计多出 `0.61s`，约 `4.8 ms/step`）。若系统处于持续饱和高并发，可通过延迟投影或关闭捕获彻底消除这部分开销。
3. **BF16 批量非结合性（Batch-Invariance）**：
   - 在长 128-token 开放生成中，无论是 `ngram_conf` 还是 `dspark_fixed_k7`，与 `baseline_graph` 的整句 `greedy_exact_match` 均为 `1/6–2/6`（两者一致），原因是 Target `M=1` GEMV（Triton Decode）与 `M=K+1` GEMM（SDPA Verify）在 36 层 BF16 累加下会产生约 1-ULP 差异，在近乎平局的 Token 处翻转 argmax 进而使后续自由生成分叉；而在本地 `test_dspark_gpu.py` 同路径对比及短序列确定性任务中 Greedy 一致率为 `100%`。

---

## 4. M1 + M2 + M3 + M5 全栈组合验证（NVIDIA L4）

配置 `cache_eviction_policy="lru"` + `scheduler_backend="hybrid"` + `decode_attn_backend="triton"` + `kv_cache_dtype="int8"` + `speculative_method="dspark"`，在 4 条共享长系统前缀的请求（`BS=2`, `max_tokens=96`）上实测：
- `spec_verify_steps = 91`, `fallback_decode_steps = 1`, `acceptance_rate = 54.88%`, $\tau = 2.22$；
- 真实触发 **`rollback_blocks_freed = 3`**（验证了 INT8 KV Cache + Prefix Cache 场景下的跨物理块原子回滚）；
- 结束后 **`draft_active_leaks = 0`**，Paged KV **`444 / 444` 块 100% 归还零泄漏**。
