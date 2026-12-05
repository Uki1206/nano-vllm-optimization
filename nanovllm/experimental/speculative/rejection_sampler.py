from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class VerificationResult:
    """单条请求的投机验证结果。"""

    accepted_tokens: list[int]  # 被接受的草稿 Token（长度 m, 0 <= m <= K）
    bonus_token: int            # 额外产出的 1 个修正/奖励 Token
    num_accepted: int           # m

    @property
    def all_emitted_tokens(self) -> list[int]:
        return self.accepted_tokens + [self.bonus_token]


def verify_draft_tokens(
    target_logits: torch.Tensor,
    draft_tokens: list[int],
    temperature: float,
    draft_probs: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> VerificationResult:
    """
    严格无损（Distribution-Preserving）投机解码接受-拒绝采样器。

    Args:
        target_logits: [K + 1, vocab_size]，Target 模型在 [anchor, d_1, ..., d_K] 位置的输出 logits。
        draft_tokens: 长度为 K 的草稿 Token 列表 [d_1, ..., d_K]。
        temperature: 采样温度；当 temperature <= 1e-4 时走严格 Greedy 路径。
        draft_probs: 可选 [K, vocab_size] 的草稿概率分布（用于 M5 Draft Model / EAGLE-3）；
            为 None 时视为确定性草稿（one-hot q(d_i) = 1，如 N-gram）。
        generator: 可选随机数生成器，用于单元测试确定性复现。

    Returns:
        VerificationResult，保证产出序列的边缘分布与 Target 模型自回归采样数学严格等价。
    """
    k = len(draft_tokens)
    assert target_logits.size(0) == k + 1, f"Expected {k + 1} logit rows, got {target_logits.size(0)}"

    # 1. Greedy 无损验证路径（与无投机基线 100% 逐 Token 精确等价）
    if temperature <= 1e-4:
        target_argmax = target_logits.argmax(dim=-1).tolist()
        accepted: list[int] = []
        for i in range(k):
            if target_argmax[i] == draft_tokens[i]:
                accepted.append(draft_tokens[i])
            else:
                return VerificationResult(
                    accepted_tokens=accepted,
                    bonus_token=target_argmax[i],
                    num_accepted=len(accepted),
                )
        return VerificationResult(
            accepted_tokens=accepted,
            bonus_token=target_argmax[k],
            num_accepted=k,
        )

    # 2. Stochastic 分布保持接受-拒绝采样（Leviathan et al., 2023）
    probs_p = F.softmax(target_logits.float() / temperature, dim=-1)  # [K + 1, V]
    device = probs_p.device
    accepted = []

    for i in range(k):
        d_tok = draft_tokens[i]
        p_row = probs_p[i]
        p_d = p_row[d_tok].item()

        if draft_probs is not None:
            q_row = draft_probs[i].float().to(device)
            q_d = max(q_row[d_tok].item(), 1e-12)
            accept_prob = min(1.0, p_d / q_d)
        else:
            # 确定性草稿（one-hot q(d_tok) = 1）：accept_prob = p(d_tok)
            q_row = None
            accept_prob = min(1.0, p_d)

        u = torch.rand((), device=device, generator=generator).item()   # 生成一个 (0, 1) 均匀随机数 u 掷骰子：命中（u < accept_prob）就收下这个草稿，继续验证下一位。
        if u < accept_prob:
            accepted.append(d_tok)
            continue

        # 拒绝：从修正残差分布 p'(x) = norm(max(0, p(x) - q(x))) 采样 bonus token
        if q_row is not None:
            residual = torch.clamp(p_row - q_row, min=0.0)  # 目标模型和草稿模型的词表ID必须 一一对应
        else:
            residual = p_row.clone()
            residual[d_tok] = 0.0

        res_sum = residual.sum().item()
        if res_sum > 1e-12:
            residual = residual / res_sum       # 新残差归一化
        else:
            # 极端数值退化保护：回退到原始 p_row
            residual = p_row
        bonus = int(torch.multinomial(residual, num_samples=1, generator=generator).item())
        return VerificationResult(
            accepted_tokens=accepted,
            bonus_token=bonus,
            num_accepted=len(accepted),
        )

    # 全部 K 个草稿均被接受：从第 K 个位置的 p_K 采样 bonus token
    bonus = int(torch.multinomial(probs_p[k], num_samples=1, generator=generator).item())
    return VerificationResult(
        accepted_tokens=accepted,
        bonus_token=bonus,
        num_accepted=k,
    )
