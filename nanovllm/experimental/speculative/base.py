from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import torch

from nanovllm.engine.sequence import Sequence


@dataclass
class DraftProposal:
    """
    统一草稿提案结构（兼容 N-gram、小模型 Draft、EAGLE-3 与 DSpark 风格置信度调度）。

    Attributes:
        token_ids: 提议的草稿 Token 序列 [d_1, ..., d_K]，长度为 K（可为 0 表示跳过投机）。
        draft_probs: 可选的草稿概率分布 [K, vocab_size]（或逐位置 q(d_i) 标量列表）；
            N-gram 等确定性草稿器为 None，神经网络 Draft Model / EAGLE-3 填充真实分布。
        confidences: 每个草稿位置预估的局部存活概率 c_i ∈ (0, 1]，供 DSpark 风格
            Confidence-Scheduled Verification 计算累积存活概率并动态截断。
    """

    token_ids: list[int] = field(default_factory=list)
    draft_probs: torch.Tensor | None = None
    confidences: list[float] = field(default_factory=list)

    def truncate(self, k: int) -> "DraftProposal":
        """
        用于在验证前将草稿截断到长度 k
        """
        if k <= 0:
            return DraftProposal()
        if k >= len(self.token_ids):
            return self
        return DraftProposal(
            token_ids=self.token_ids[:k],
            draft_probs=self.draft_probs[:k] if self.draft_probs is not None else None,
            confidences=self.confidences[:k],
        )


class BaseDrafter(ABC):
    """可插拔投机草稿器抽象基类（统一覆盖无状态 N-gram 与有状态 DSpark 等草稿模型）。"""

    target_layer_ids: tuple[int, ...] | None = None

    @abstractmethod
    def propose(self, seq: Sequence, max_k: int) -> DraftProposal:
        raise NotImplementedError

    def on_prefill_complete(
        self,
        seq: Sequence,
        target_hidden: torch.Tensor,
        start_offset: int,
        block_manager=None,
    ) -> None:
        return None

    def on_verify_complete(
        self,
        seq: Sequence,
        target_hidden: torch.Tensor,
        num_accepted: int,
    ) -> None:
        return None

    def on_decode_step(
        self,
        seq: Sequence,
        target_hidden: torch.Tensor,
    ) -> None:
        return None

    def on_seq_finished(self, seq_id: int) -> None:
        return None

    def bind_target_model(self, target_model) -> None:
        return None

    def clear_all_states(self) -> None:
        return None


@dataclass
class SpeculativeMetrics:
    """投机解码运行时指标（区分投机步、熔断回退步、接受率、平均接受长度 τ 与 KV 回滚量）。"""

    total_decode_steps: int = 0             # 总解码步数，即整个生成过程中，目标大模型总共跑了多少步，通常等于下面两项之和
    spec_verify_steps: int = 0              # 执行了投机验证的步数
    fallback_decode_steps: int = 0          # 触发熔断或跳过投机，回退到普通解码的步数

    total_proposed_raw: int = 0             # 草稿器原始提议的 Token 总数，通常等于下面两项之和
    total_verified_draft_tokens: int = 0    # 经过截断后，实际送入大模型验证的草稿 Token 总数
    total_truncated_tokens: int = 0         # 验证前被置信度调度截断丢弃的 Token 总数
    total_accepted_draft_tokens: int = 0    # 通过大模型验证、最终被接受的草稿 Token 总数
    total_emitted_tokens: int = 0           # 实际输出给用户的 Token 总数（被接受的草稿 + 大模型额外修正/生成的 1 个 Token）

    rollback_blocks_freed: int = 0          # 草稿被拒绝后，KV Cache 回滚释放的物理块（Block）总数（对应 PagedAttention 内存管理）
    acceptance_histogram: dict[int, int] = field(default_factory=dict)  # 接受长度直方图，格式为 {单次接受的草稿数: 出现次数}

    def record_verification(
        self,
        raw_k: int,
        verified_k: int,
        accepted: int,
        emitted: int,
        freed_blocks: int,
    ) -> None:
        self.total_proposed_raw += raw_k
        self.total_verified_draft_tokens += verified_k
        self.total_truncated_tokens += max(0, raw_k - verified_k)
        self.total_accepted_draft_tokens += accepted
        self.total_emitted_tokens += emitted
        self.rollback_blocks_freed += freed_blocks
        self.acceptance_histogram[accepted] = self.acceptance_histogram.get(accepted, 0) + 1

    @property
    def acceptance_rate(self) -> float:
        """
        草稿接受度
        """
        if self.total_verified_draft_tokens == 0:
            return 0.0
        return self.total_accepted_draft_tokens / self.total_verified_draft_tokens

    @property
    def mean_acceptance_length(self) -> float:
        """每步投机验证平均产出 Token 数 τ = 1 + accepted / num_verified_seqs。"""
        total_events = sum(self.acceptance_histogram.values())
        if total_events == 0:
            return 1.0
        return self.total_emitted_tokens / total_events

    def snapshot(self) -> dict:
        return {
            "total_decode_steps": self.total_decode_steps,
            "spec_verify_steps": self.spec_verify_steps,
            "fallback_decode_steps": self.fallback_decode_steps,
            "total_proposed_raw": self.total_proposed_raw,
            "total_verified_draft_tokens": self.total_verified_draft_tokens,
            "total_truncated_tokens": self.total_truncated_tokens,
            "total_accepted_draft_tokens": self.total_accepted_draft_tokens,
            "total_emitted_tokens": self.total_emitted_tokens,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "mean_acceptance_length": round(self.mean_acceptance_length, 4),
            "rollback_blocks_freed": self.rollback_blocks_freed,
            "acceptance_histogram": dict(sorted(self.acceptance_histogram.items())),
        }
