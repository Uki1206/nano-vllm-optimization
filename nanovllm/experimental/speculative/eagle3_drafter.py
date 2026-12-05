from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import torch

from nanovllm.engine.sequence import Sequence
from nanovllm.experimental.speculative.base import BaseDrafter, DraftProposal
from nanovllm.experimental.speculative.eagle3_model import Eagle3DraftModel


@dataclass
class _Eagle3SeqState:
    """单条请求专属的 EAGLE-3 增量状态。"""

    stable_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None  # 单层 (k, v): [1, H_kv, stable_len, D]
    pending_target_ctx: Optional[torch.Tensor] = None              # [pending_len, H]（已经过 fc）
    total_seen_tokens: int = 0
    aligned: bool = True


class Eagle3Drafter(BaseDrafter):
    """
    基于 EAGLE-3（单层特征融合自回归 + 32K 压缩词表 `d2t` 映射）的投机草稿器。

    与 DSparkDrafter 的核心架构对比：
    - DSpark：5 层双向块扩散，**单次前向**并行产出 7 个槽位隐藏状态 + Markov 头 + 校准置信度头；
    - EAGLE-3：1 层因果解码器（权重仅 ~436 MB，共享 Target Embedding），每步消费移位配对
      `(token_{t+1}, target_hidden_t)` 更新 `stable_kv`，随后**自回归循环 K-1 步**串联生成
      `[d_1, ..., d_K]`，临时投机 KV 在步末丢弃（`stable_kv` 永远精确停留在已确认长度 `start`）。
    """

    def __init__(
        self,
        model: Eagle3DraftModel,
        max_prefix_cache_blocks: int = 64,
    ):
        self.model = model
        self.target_layer_ids = model.target_layer_ids
        self.max_prefix_cache_blocks = max(0, int(max_prefix_cache_blocks))
        self._states: dict[int, _Eagle3SeqState] = {}
        self._prefix_ctx_cache: OrderedDict[int, torch.Tensor] = OrderedDict()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        num_target_layers: Optional[int] = None,
        device: str | torch.device = "cuda",
        dtype: Optional[torch.dtype] = None,
        max_prefix_cache_blocks: int = 64,
    ) -> "Eagle3Drafter":
        model = Eagle3DraftModel.from_pretrained(
            model_path,
            num_target_layers=num_target_layers,
            device=device,
            dtype=dtype,
        )
        return cls(model=model, max_prefix_cache_blocks=max_prefix_cache_blocks)

    def bind_target_model(self, target_model) -> None:
        self.model.bind_target_embed_weight(target_model.model.embed_tokens.weight)

    @property
    def active_seq_count(self) -> int:
        return len(self._states)

    def _put_prefix_block(self, block_hash: int, ctx_slice: torch.Tensor) -> None:
        if self.max_prefix_cache_blocks <= 0 or block_hash == -1:
            return
        if block_hash in self._prefix_ctx_cache:
            self._prefix_ctx_cache.move_to_end(block_hash)
            return
        self._prefix_ctx_cache[block_hash] = ctx_slice.detach().clone()
        while len(self._prefix_ctx_cache) > self.max_prefix_cache_blocks:
            self._prefix_ctx_cache.popitem(last=False)

    def _get_prefix_block(self, block_hash: int) -> Optional[torch.Tensor]:
        if block_hash == -1:
            return None
        ctx = self._prefix_ctx_cache.get(block_hash)
        if ctx is not None:
            self._prefix_ctx_cache.move_to_end(block_hash)
        return ctx

    def _cache_completed_prefix_blocks(
        self,
        seq: Sequence,
        full_pending_ctx: torch.Tensor,
        block_manager,
    ) -> None:
        if block_manager is None or self.max_prefix_cache_blocks <= 0:
            return
        block_size = block_manager.block_size
        num_full_blocks = full_pending_ctx.size(0) // block_size
        for blk_idx in range(min(num_full_blocks, len(seq.block_table))):
            bid = seq.block_table[blk_idx]
            block_hash = block_manager.blocks[bid].hash
            if block_hash != -1:
                start = blk_idx * block_size
                end = start + block_size
                self._put_prefix_block(block_hash, full_pending_ctx[start:end])

    def on_prefill_complete(
        self,
        seq: Sequence,
        target_hidden: torch.Tensor,
        start_offset: int,
        block_manager=None,
    ) -> None:
        ctx_chunk = self.model.project_target_hidden(target_hidden)  # [chunk_len, H]
        chunk_len = int(ctx_chunk.size(0))

        if start_offset == 0:
            self._states[seq.seq_id] = _Eagle3SeqState(
                stable_kv=None,
                pending_target_ctx=ctx_chunk,
                total_seen_tokens=chunk_len,
                aligned=True,
            )
            self._cache_completed_prefix_blocks(seq, ctx_chunk, block_manager)
            return

        existing = self._states.get(seq.seq_id)
        if (
            existing is not None
            and existing.aligned
            and existing.stable_kv is None
            and existing.total_seen_tokens == start_offset
        ):
            if existing.pending_target_ctx is None:
                existing.pending_target_ctx = ctx_chunk
            else:
                existing.pending_target_ctx = torch.cat([existing.pending_target_ctx, ctx_chunk], dim=0)
            existing.total_seen_tokens += chunk_len
            self._cache_completed_prefix_blocks(seq, existing.pending_target_ctx, block_manager)
            return

        reconstructed = False
        if block_manager is not None and start_offset % block_manager.block_size == 0:
            num_prefix_blocks = start_offset // block_manager.block_size
            prefix_slices: list[torch.Tensor] = []
            for blk_idx in range(num_prefix_blocks):
                if blk_idx >= len(seq.block_table):
                    break
                bid = seq.block_table[blk_idx]
                cached_slice = self._get_prefix_block(block_manager.blocks[bid].hash)
                if cached_slice is None:
                    break
                prefix_slices.append(cached_slice)
            if len(prefix_slices) == num_prefix_blocks:
                full_ctx = torch.cat(prefix_slices + [ctx_chunk], dim=0)
                self._states[seq.seq_id] = _Eagle3SeqState(
                    stable_kv=None,
                    pending_target_ctx=full_ctx,
                    total_seen_tokens=start_offset + chunk_len,
                    aligned=True,
                )
                self._cache_completed_prefix_blocks(seq, full_ctx, block_manager)
                reconstructed = True

        if not reconstructed:
            self._states[seq.seq_id] = _Eagle3SeqState(
                stable_kv=None,
                pending_target_ctx=None,
                total_seen_tokens=start_offset + chunk_len,
                aligned=False,
            )

    def on_verify_complete(
        self,
        seq: Sequence,
        target_hidden: torch.Tensor,
        num_accepted: int,
    ) -> None:
        state = self._states.get(seq.seq_id)
        if state is None or not state.aligned:
            return
        confirmed_hidden = target_hidden[: num_accepted + 1]
        ctx_chunk = self.model.project_target_hidden(confirmed_hidden)
        if state.pending_target_ctx is None:
            state.pending_target_ctx = ctx_chunk
        else:
            state.pending_target_ctx = torch.cat([state.pending_target_ctx, ctx_chunk], dim=0)
        state.total_seen_tokens += int(ctx_chunk.size(0))

    def on_decode_step(
        self,
        seq: Sequence,
        target_hidden: torch.Tensor,
    ) -> None:
        state = self._states.get(seq.seq_id)
        if state is None or not state.aligned:
            return
        if target_hidden.ndim == 1:
            target_hidden = target_hidden.unsqueeze(0)
        ctx_chunk = self.model.project_target_hidden(target_hidden)
        if state.pending_target_ctx is None:
            state.pending_target_ctx = ctx_chunk
        else:
            state.pending_target_ctx = torch.cat([state.pending_target_ctx, ctx_chunk], dim=0)
        state.total_seen_tokens += int(ctx_chunk.size(0))

    def on_seq_finished(self, seq_id: int) -> None:
        self._states.pop(seq_id, None)

    def clear_all_states(self) -> None:
        self._states.clear()
        self._prefix_ctx_cache.clear()

    def get_draft_kv_len(self, seq_id: int) -> int:
        state = self._states.get(seq_id)
        if state is None or state.stable_kv is None:
            return 0
        return int(state.stable_kv[0].size(-2))

    def propose(self, seq: Sequence, max_k: int) -> DraftProposal:
        if max_k <= 0:
            return DraftProposal()
        state = self._states.get(seq.seq_id)
        if state is None or not state.aligned:
            return DraftProposal()

        start = seq.num_cached_tokens
        if state.total_seen_tokens != start or len(seq.token_ids) != start + 1:
            return DraftProposal()

        stable_len = 0 if state.stable_kv is None else int(state.stable_kv[0].size(-2))
        if state.pending_target_ctx is None or stable_len + int(state.pending_target_ctx.size(0)) != start:
            return DraftProposal()

        device = self.model.device

        # 1. 消化全部已确认上下文：移位配对 token_ids[stable_len+1 : start+1] 与 target_ctx[stable_len : start]
        shifted_tokens = seq.token_ids[stable_len + 1 : start + 1]
        in_ids = torch.tensor([shifted_tokens], dtype=torch.long, device=device)
        in_hidden = state.pending_target_ctx.unsqueeze(0)  # [1, ctx_len, H]
        pos_ids = torch.arange(stable_len, start, dtype=torch.long, device=device).unsqueeze(0)

        out_hidden, stable_kv = self.model.forward_step(
            input_ids=in_ids,
            hidden_states=in_hidden,
            position_ids=pos_ids,
            past_kv=state.stable_kv,
        )
        # 持久化已确认上下文的 stable_kv（长度精确等于 start），清空 pending
        state.stable_kv = stable_kv
        state.pending_target_ctx = None

        # 2. 采样第 1 个草稿 Token d_1，并自回归循环 K-1 步生成 [d_2, ..., d_K]
        cur_hidden = out_hidden[:, -1:, :]
        spec_kv = stable_kv

        draft_tokens: list[int] = []
        draft_probs_list: list[torch.Tensor] = []
        confidences: list[float] = []

        tok_id, probs_row, conf = self.model.sample_next_token(cur_hidden, temperature=seq.temperature)
        draft_tokens.append(tok_id)
        confidences.append(conf)
        if probs_row is not None:
            draft_probs_list.append(probs_row)

        for step in range(1, max_k):
            step_ids = torch.tensor([[tok_id]], dtype=torch.long, device=device)
            step_pos = torch.tensor([[start + step - 1]], dtype=torch.long, device=device)
            cur_hidden, spec_kv = self.model.forward_step(
                input_ids=step_ids,
                hidden_states=cur_hidden,
                position_ids=step_pos,
                past_kv=spec_kv,
            )
            tok_id, probs_row, conf = self.model.sample_next_token(cur_hidden, temperature=seq.temperature)
            draft_tokens.append(tok_id)
            confidences.append(conf)
            if probs_row is not None:
                draft_probs_list.append(probs_row)

        draft_probs = torch.stack(draft_probs_list, dim=0) if draft_probs_list else None
        return DraftProposal(
            token_ids=draft_tokens,
            draft_probs=draft_probs,
            confidences=confidences,
        )
