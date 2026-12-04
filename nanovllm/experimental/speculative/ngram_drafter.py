from nanovllm.engine.sequence import Sequence
from nanovllm.experimental.speculative.base import BaseDrafter, DraftProposal


class NgramDrafter(BaseDrafter):
    """
    基于 Prompt/Suffix 查找的 N-gram 投机草稿器（零额外显存、纯 CPU 轻量匹配）。

    算法：
    - 从 max_ngram 递减到 min_ngram，用序列末尾长度为 n 的后缀作为查询键；
    - 在历史 token_ids[:-1] 中查找最近一次匹配位置（优先最近出现，贴合代码/文档局部性）；
    - 提取该匹配位置之后连续最多 max_k 个 Token 作为草稿提案；
    - 同时为每个草稿位置生成启发式置信度 c_i（匹配 n 越长初始置信度越高、随草稿深度衰减），
      以便无缝驱动 DSpark 风格的 Confidence-Scheduled Verification 动态截断。
    """

    def __init__(
        self,
        min_ngram: int = 2,
        max_ngram: int = 4,
        base_decay: float = 0.90,
    ):
        if min_ngram < 1 or max_ngram < min_ngram:
            raise ValueError("Require 1 <= min_ngram <= max_ngram")
        if not 0.0 < base_decay <= 1.0:
            raise ValueError("base_decay must be in (0, 1]")
        self.min_ngram = min_ngram
        self.max_ngram = max_ngram
        self.base_decay = base_decay

    def propose(self, seq: Sequence, max_k: int) -> DraftProposal:
        if max_k <= 0:
            return DraftProposal()

        tokens = seq.token_ids
        length = len(tokens)
        if length <= self.min_ngram:
            return DraftProposal()

        upper_n = min(self.max_ngram, length - 1)
        for n in range(upper_n, self.min_ngram - 1, -1):
            suffix = tokens[length - n :]
            # 从后往前扫描，优先命中最近的上下文片段（如代码编辑、多轮改写）
            limit = length - n - 1
            for start in range(limit, -1, -1):
                if tokens[start : start + n] == suffix:
                    draft_start = start + n
                    # 仅取匹配位置之后到当前末尾之前（或允许连续延续）的最多 max_k 个 Token
                    draft_end = min(draft_start + max_k, length)
                    if draft_end <= draft_start:
                        continue
                    draft_tokens = tokens[draft_start:draft_end]
                    # 匹配阶数 n 越长，首位置基础置信度越高（如 n=2->0.72, n=3->0.82, n=4->0.90）
                    base_conf = min(0.95, 0.52 + 0.10 * n)
                    confidences = [
                        max(0.05, base_conf * (self.base_decay ** idx))
                        for idx in range(len(draft_tokens))
                    ]
                    return DraftProposal(
                        token_ids=list(draft_tokens),
                        draft_probs=None,
                        confidences=confidences,
                    )

        return DraftProposal()
