# M5 进阶对比报告：N-gram vs EAGLE-3 vs DeepSeek DSpark 同靶点全景评测

> **里程碑**：M5.5 (`v0.7-speculative-eagle3-vs-dspark`)  
> **核心目标**：在 `nano-vLLM` 同一套投机解码运行时与同一靶点模型（**`Qwen/Qwen3-4B`**, NVIDIA L4 24GB）上，正面横向对比三大代表性范式：
> 1. **零显存统计法**：`N-gram`（M4）
> 2. **单层特征融合自回归法**：**`EAGLE-3`**（`AngelSlim/Qwen3-4B_eagle3`，1 层因果解码器 + 共享 Target Embedding + `32K→152K` `d2t` 压缩词表）
> 3. **多层双向块扩散法**：**`DeepSeek DSpark`**（`deepseek-ai/dspark_qwen3_4b_block7`，5 层非因果并行块扩散 + `VanillaMarkov` + 校准 `AcceptRatePredictor`）

---

## 1. 三大范式系统架构对比

| 架构维度 | N-gram (`NgramDrafter`) | EAGLE-3 (`Eagle3Drafter`) | DeepSeek DSpark (`DSparkDrafter`) |
| :--- | :--- | :--- | :--- |
| **草稿生成范式** | CPU 历史窗口后缀精确匹配 | **1 层因果 Transformer 自回归循环 $K$ 步** | **5 层双向块扩散 Transformer 单步并行起草 7 位** |
| **Target 隐藏层捕获** | 无 | 3 层 `(1, 17, 32)`（等价 HF `[2, 18, 33]`） | 5 层 `(1, 9, 17, 25, 33)` |
| **特征融合方式** | 无 | `cat([RMSNorm(embed), RMSNorm(fc(3H))])` 送入 `2H` 宽 QKV | `hidden_norm(fc(5H))` 作为 K/V 上下文注入，Q 仅来自 `[anchor, MASK×6]` |
| **词表与 Embedding** | 无权重 | **共享 Target `embed_tokens`** + 32K 压缩 `lm_head` + `d2t` 映射 | 独立 `embed_tokens` & 152K `lm_head` + `rank=256` `VanillaMarkov` |
| **Draft KV 管理** | 无状态 | 移位配对 `(token_{t+1}, h_t)` 更新 `stable_kv`，步末丢弃临时 KV | 每步块扩散后 **`crop(start)`** 丢弃尾部 7 个噪声 KV |
| **置信度信号来源** | 启发式前缀衰减 | 草稿 32K Softmax 最大概率（未显式校准） | 独立训练的 **`AcceptRatePredictor`** 校准头 |
| **实测草稿常驻显存** | **0 MB** | **418.16 MB**（仅为 DSpark 的 **15.7%**） | **2,665.90 MB**（EAGLE-3 的 `6.38×`） |
| **24GB L4 可用 KV 容量** | **299 块**（76,544 tok） | **286~287 块**（仅损失 `-4.3%`；INT8 下 **564 块**） | **225 块**（损失 `-24.7%`；INT8 下 **444 块**） |

---

## 2. 纯 Draft-Step 算子微基准：串行 $O(K)$ vs 并行 $O(1)$

在同一块 NVIDIA L4 上隔离测量单次 `propose()` 的纯 GPU 耗时（不含 Target 验证，30 次平均）：

| 上下文长度 `ctx_len` | EAGLE-3 `K=2` | EAGLE-3 `K=3` | EAGLE-3 `K=5` | EAGLE-3 `K=7` | **DSpark `K=7`（5 层并行）** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **128** | — | — | 13.531 ms | 19.104 ms | **13.546 ms** |
| **512** | **5.677 ms** | **8.581 ms** | 13.620 ms | 19.115 ms | **13.592 ms** |
| **1024** | — | — | 13.677 ms | 19.162 ms | **13.590 ms** |
| **单 Token 摊销起草耗时** | 2.84 ms/tok | 2.86 ms/tok | 2.72 ms/tok | 2.73 ms/tok | **1.94 ms/tok** |

**核心硬件洞察**：
- 尽管 EAGLE-3 只有 1 层、权重比 DSpark 小 **`6.38×`**，但受限于自回归串行依赖，其起草延迟严格随 $K$ 线性增长（`K=2: 5.68 ms → K=3: 8.58 ms → K=5: 13.62 ms → K=7: 19.12 ms`）；
- **DSpark 5 层并行起草 7 个 Token 仅需 `13.59 ms`**，与 1 层 EAGLE-3 起草 5 个 Token 打平，比同长度 EAGLE-3 `K=7`（`19.12 ms`）反而**快 `28.9%`**！这就是半自回归块扩散用“单步大矩阵并行度”换取“低起草延迟”的直接硬件实证。

---

## 3. 分域单请求端到端对比（`Qwen/Qwen3-4B`, `BS = 1`, `max_tokens = 128`, 6 Prompts/Domain）

> 所有实验在同型号 NVIDIA L4（24GB）上使用完全相同的 18 条 Code / Math / Chat 提示词与 Greedy 解码；本地 RTX 3060 同步通过了全部 46 项单测与 EAGLE-3 Eager 100% Greedy 无损门禁（[test_eagle3.py](../../tests/unit/test_eagle3.py)、[test_eagle3_gpu.py](../../tests/correctness/test_eagle3_gpu.py)）。

| 方法 | Code (tok/s / $\tau$) | Math (tok/s / $\tau$) | Chat (tok/s / $\tau$) | 相对 Eager 加速 (Code/Math/Chat) | 相对 Graph 加速 (Code/Math/Chat) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_eager` | 18.62 / 1.00 | 18.82 / 1.00 | 18.85 / 1.00 | 1.00× / 1.00× / 1.00× | 0.63× / 0.63× / 0.63× |
| `baseline_graph` (CUDA Graph) | 29.73* / 1.00 | 29.73* / 1.00 | 29.74* / 1.00 | 1.60× / 1.58× / 1.58× | **1.00× / 1.00× / 1.00×** |
| `ngram_conf` (`K=4`) | 27.60 / 1.71 | 26.43 / 1.65 | 27.83 / 1.55 | 1.48× / 1.40× / 1.48× | 0.96× / 0.92× / 0.96× |
| `eagle3_fixed_k2` | 23.50 / 1.94 | 25.87 / 2.12 | 22.77 / 1.83 | 1.26× / 1.37× / 1.21× | 0.79× / 0.87× / 0.77× |
| **`eagle3_fixed_k3` (EAGLE-3 峰值)** | **25.16 / 2.10** | **27.46 / 2.30** | **23.06 / 1.94** | **1.35× / 1.46× / 1.22×** | 0.85× / 0.92× / 0.78× |
| `eagle3_fixed_k5` | 24.05 / 2.13 | 26.72 / 2.37 | 21.76 / 1.96 | 1.29× / 1.42× / 1.15× | 0.81× / 0.90× / 0.73× |
| `eagle3_fixed_k7` | 22.44 / 2.13 | 24.94 / 2.39 | 20.78 / 1.96 | 1.21× / 1.33× / 1.10× | 0.75× / 0.84× / 0.70× |
| **`dspark_fixed_k7` (`K=7`)** | **46.19 / 4.38** | **71.23 / 6.68** | **36.19 / 3.38** | **2.48× / 3.78× / 1.92×** | **1.60× / 2.47× / 1.25×** |

*\*注：DSpark 批次测得 `baseline_graph = 28.88 tok/s`，EAGLE-3 批次同卡测得 `29.73 tok/s`（云端 L4 动态 Boost 波动约 2.9%），各方法加速比均按同批次 `baseline_graph` 计算。*

### 深度量化归因：为什么 EAGLE-3 赢了 Eager (`1.22×–1.46×`) 却未超过 CUDA Graph？
1. **接受长度与官方基准完全对齐**：腾讯 `AngelSlim/Qwen3-4B_eagle3` 官方在 vLLM v0.11.2 上公布的接受长度即为 `MT-bench 2.07 / HumanEval 2.10 / GSM8K 2.08`；我们的原生 `nano-vLLM` 实现实测 **`Code 2.10–2.13`、`Math 2.30–2.39`、`Chat 1.94–1.96`**，完全一致，排除了实现正确性问题。
2. **Eager-Verify 盈亏平衡点 $\tau^*$ 推导**：
   - `baseline_graph` 单步耗时 $T_{\text{graph}}(1) = 33.6\text{ ms}$；
   - `baseline_eager` 单步耗时 $T_{\text{eager}}(1) = 53.2\text{ ms}$（纯 Python 调度 + Kernel Launch 额外开销约 `19.6 ms`）；
   - 当前 Target Verify 走 Eager 变长路径（未录制 Verify CUDA Graph），对于 EAGLE-3 `K=3`：单步总耗时 $T_{\text{verify}}(4) + T_{\text{draft}}(3) + T_{\text{post}} \approx 56 + 8.6 + 15 \approx 80\text{ ms}$，**要跑赢 CUDA Graph 至少需要 $\tau^* = 80 / 33.6 \approx 2.38$**；
   - EAGLE-3 单层模型受容量限制，$\tau$ 在 `K=3` 就已饱和在 `1.94–2.30`（`K=5/7` 后第 5~7 位接受率跌至 `0%`），刚好卡在 Eager-Verify 盈亏平衡线下方；**因此 EAGLE-3 在生产引擎（vLLM/SGLang）中强依赖 Target Verify + Draft 双侧 CUDA Graph 才能稳定超越纯 Decode Graph**；
   - 反观 **DeepSeek DSpark**，凭借 5 层大容量 + Markov 联合建模，将 $\tau$ 推高至 **`3.38–6.68`**，远超盈亏平衡线，即使 Target Verify 走 Eager 依然实现 **`1.25×–2.47×` 相对 CUDA Graph 的大幅净收益**。

---

## 4. 置信度校准对比：训练校准头（DSpark）vs 原始 Softmax（EAGLE-3）

| 领域 | 指标 | EAGLE-3 原始 Softmax Max-Prob | **DSpark 训练 `AcceptRatePredictor`** | 结论 |
| :--- | :--- | :---: | :---: | :--- |
| **Code** | AUROC / ECE | 0.7982 / 0.1039 (`pred 0.257` vs `real 0.164`) | **0.8364 / 0.0902** (`pred 0.487` vs `real 0.489`) | Softmax 系统性高估 **`+57%`**；DSpark 均值近乎零偏 |
| **Math** | AUROC / ECE | 0.7594 / 0.1111 (`pred 0.307` vs `real 0.203`) | **0.8770 / 0.0872** (`pred 0.868` vs `real 0.829`) | DSpark AUROC 高 **`+11.8 pts`** |
| **Chat** | AUROC / ECE | 0.8623 / 0.0730 (`pred 0.204` vs `real 0.142`) | **0.8640 / 0.0726** (`pred 0.373` vs `real 0.348`) | EAGLE-3 位置 3~6 真实接受率跌至 `0~3.5%` 但 Softmax 仍预测 `5~11%` |

---

## 5. 并发扩展与高并发熔断对比（`BS = 1 / 4 / 8 / 16`）

| 并发 `BS` | `baseline_graph` | `eagle3_fixed_k5` | `eagle3_fixed_k7` | `eagle3_load_aware` | `dspark_fixed_k7` | `dspark_load_aware` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BS = 1** | 28.81–29.73 | 25.40 ($\tau=2.27$) | 23.85 ($\tau=2.27$) | 23.13 ($\tau=2.25$) | **47.94** ($\tau=4.38$) | 43.36 ($\tau=3.97$) |
| **BS = 4** | 84.04 | 39.84 ($\tau=2.21$) | 42.78 ($\tau=2.21$) | 36.49 ($\tau=1.89$) | **93.79** ($\tau=4.62$) | 79.14 ($\tau=3.82$) |
| **BS = 8** | **225.19** | 55.51 ($\tau=2.12$) | 47.77 ($\tau=2.12$) | 34.81 ($\tau=1.56$) | 115.29 ($\tau=4.75$) | 80.73 ($\tau=3.35$) |
| **BS = 16** | **430.24** | 60.90 ($\tau=2.13$) | 52.47 ($\tau=2.14$) | **409.18** (**`7.80×`** vs K7, **`95.1%`** Graph) | 120.44 ($\tau=4.59$) | **381.50** (**`3.17×`** vs K7, **`88.7%`** Graph) |

**亮点**：
- 在 `BS = 16` 高并发下，若不做负载感知熔断，EAGLE-3 `K=7` 会触发 `16 × 7 = 112` 次串行 Draft 前向导致吞吐崩塌至 `52.47 tok/s`（Graph 的 `12%`）；
- 开启我们的高并发熔断后，**EAGLE-3 保住了 `409.18 tok/s`（`7.80×` 提升，达纯 CUDA Graph 峰值的 `95.1%`！）**——甚至高于 DSpark 的 `381.50 tok/s`（`88.7%`），因为 EAGLE-3 仅需同步捕获/投影 3 层（`3×H`）而非 5 层（`5×H`）隐藏状态！
- **全栈零泄漏**：`M1 LRU + M2 Hybrid/Triton + M3 INT8 KV + EAGLE-3` 全栈实测通过，`draft_active_leaks = 0`，Paged KV `564 / 564` 块零泄漏。

---

## 6. 工程选型指南（什么时候用哪一种？）

1. **高重复编辑 / RAG 摘录 / 极度显存受限**：选 **`N-gram`**（0 显存，M4 代码编辑实测 `4.19×`）。
2. **显存紧张的多租户 Serving / 边缘卡 + 已具备双侧 CUDA Graph**：选 **`EAGLE-3`（短链 `K=2..3`）**（草稿仅 `418 MB`，比 DSpark 省 **`6.38×`** 显存、多留 **`+27%`** KV Cache 容量，高并发熔断保峰达 `95.1%`）。
3. **显存充裕、追求极限单请求低延迟（TPOT）与高接受长度（代码/数学/长推理）**：选 **`DeepSeek DSpark`**（单步并行起草 7 位仅 `13.59 ms`，$\tau$ 高达 `3.38–6.68`，无需 Verify Graph 即可超越 CUDA Graph `1.25×–2.47×`，且自带校准 Confidence Head）。
