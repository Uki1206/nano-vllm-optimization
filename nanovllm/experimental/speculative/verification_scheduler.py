from nanovllm.experimental.speculative.base import DraftProposal


class ConfidenceVerificationScheduler:
    """
    DSpark 风格置信度 + 负载感知验证截断调度器（Confidence-Scheduled Verification）。

    核心思想：
    - 传统定长投机在高并发（Compute-bound 逼近）或低接受率场景下，盲目验证长草稿块会
      浪费大量 Target GPU 算力（Verification Waste）；
    - 本调度器在每步验证前结合三个信号动态决定每条请求的实际验证长度 k_eff：
      1) 累积存活概率（Cumulative Survival Probability）：S_j = Π_{i=1..j} c_i，
         按序列实时截断，仅保留 S_j >= theta(batch_size) 的高价值前缀；
      2) 并发负载阈值 theta(batch_size)：并发 Batch 越大，单 Token 验证边际成本越高，
         动态抬高截断阈值（极高并发时可自动退回 k_eff=0，零浪费回退到 CUDA Graph Decode）；
      3) 滑动窗口 EMA 接受率反馈：当历史接受率持续偏低时自动收紧阈值，抑制低重复负载
         （如开放域 Chat）下的无效验证开销。
    """

    def __init__(
        self,
        max_spec_tokens: int = 4,
        mode: str = "confidence",
        base_threshold: float = 0.45,
        load_slope: float = 0.06,
        max_spec_batch_size: int = 8,
        ema_alpha: float = 0.2,
        confidence_mode: str = "cumprod",
        ema_penalty_weight: float = 0.6,
    ):
        if max_spec_tokens < 1:
            raise ValueError("max_spec_tokens must be >= 1")
        if mode not in ("fixed", "confidence"):
            raise ValueError("spec_schedule_mode must be 'fixed' or 'confidence'")
        if confidence_mode not in ("cumprod", "per_pos"):
            raise ValueError("confidence_mode must be 'cumprod' or 'per_pos'")
        self.max_spec_tokens = max_spec_tokens
        self.mode = mode
        self.base_threshold = base_threshold
        self.load_slope = load_slope
        self.max_spec_batch_size = max_spec_batch_size
        self.ema_alpha = ema_alpha
        self.confidence_mode = confidence_mode
        self.ema_penalty_weight = ema_penalty_weight
        self.ema_accept_rate: float | None = None

    def should_skip_batch(self, active_batch_size: int) -> bool:
        """高并发硬熔断快速前置检查：触发时直接跳过 Drafter 前向，零开销回退至 CUDA Graph。"""
        return self.mode == "confidence" and active_batch_size > self.max_spec_batch_size

    def effective_threshold(self, active_batch_size: int) -> float:
        """根据当前并发 Batch Size 与历史接受率计算动态截断阈值 θ。"""
        # 1. 负载项：并发越大，阈值越高（例如 BS=1 -> base, BS=4 -> base+0.18）
        theta = self.base_threshold + self.load_slope * max(0, active_batch_size - 1)
        # 2. 接受率反馈项：历史接受率低于 0.5 时额外抬高阈值，避免低重复对话空转
        if self.ema_accept_rate is not None and self.ema_accept_rate < 0.5 and self.ema_penalty_weight > 0.0:
            theta += (0.5 - self.ema_accept_rate) * self.ema_penalty_weight
        return min(0.98, theta)

    def select_verify_length(
        self,
        proposal: DraftProposal,
        active_batch_size: int,
        hard_limit: int,
    ) -> int:
        """为单条请求计算本轮应送入 Target 验证的草稿长度 k_eff。"""
        
        # 1.计算硬上限 raw_k
        raw_k = min(len(proposal.token_ids), self.max_spec_tokens, hard_limit)
        if raw_k <= 0:
            return 0

        # 2.固定模式直通，退化为传统的定长投机解码
        if self.mode == "fixed":
            return raw_k

        # 3.高并发硬熔断：超出最大投机并发度时直接熔断，让引擎回退到高吞吐纯 Decode CUDA Graph
        if active_batch_size > self.max_spec_batch_size:
            return 0

        # 4.计算动态阈值与兜底，如果草稿器没有提供 confidences（空列表），无法做置信度截断，直接兜底返回 raw_k
        theta = self.effective_threshold(active_batch_size)
        if not proposal.confidences:
            return raw_k

        # 5. 按置信度策略逐位截断：
        #    - cumprod: 累积存活概率 S_j = Π_{i=1..j} c_i >= theta
        #    - per_pos: DeepSpec 原版逐位置边际置信度 c_j >= theta
        survival = 1.0
        selected = 0
        for i in range(raw_k):
            c_i = max(0.0, min(1.0, proposal.confidences[i]))
            score = c_i if self.confidence_mode == "per_pos" else (survival * c_i)
            survival *= c_i
            if score >= theta:
                selected = i + 1
            else:
                break
        return selected

    def observe_batch(self, total_verified: int, total_accepted: int) -> None:
        """
        在整个 Batch 完成一轮投机验证后调用，用来更新调度器内部的 self.ema_accept_rate，供下一轮的 effective_threshold() 使用
        """
        if total_verified <= 0: # 过滤空验证步
            return
        
        # 计算本轮真实接受率
        rate = total_accepted / total_verified
        if self.ema_accept_rate is None:    # 首轮冷启动
            self.ema_accept_rate = rate
        else:
            self.ema_accept_rate = (
                self.ema_alpha * rate + (1.0 - self.ema_alpha) * self.ema_accept_rate   # 后续平滑更新,例如新的一轮只占 20% 权重，历史惯性占 80%
            )
