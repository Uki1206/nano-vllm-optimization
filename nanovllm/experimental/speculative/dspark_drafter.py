from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import torch

from nanovllm.engine.sequence import Sequence
from nanovllm.experimental.speculative.base import BaseDrafter, DraftProposal
from nanovllm.experimental.speculative.dspark_model import Qwen3DSparkDraftModel


@dataclass
class _DSparkSeqState:
    """单条请求专属的 DSpark 增量推理状态。"""

    past_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None
    pending_target_ctx: Optional[torch.Tensor] = None  # [pending_len, hidden_size]
    total_seen_tokens: int = 0
    aligned: bool = True


class DSparkDrafter(BaseDrafter):
    """
    基于 DeepSeek DSpark 的半自回归块扩散草稿器（适配 nano-vLLM 连续批处理与 Prefix Caching）。

    核心设计：
    1. 维护每条请求的增量 Draft KV Cache（每步草稿后立即 crop(start) 丢弃临时噪声 KV，永不回滚）；
    2. 仅缓存经过 hidden_norm(fc(target_hidden)) 压缩后的 1×H 上下文（比 5×H 原始特征节省 80% 显存）；
    3. 内置有界 LRU 的块级 Prefix Context Cache（按 BlockManager 链式 block.hash 索引），
       使 M1 Prefix Caching 与 M5 DSpark 能够无缝组合，命中共享前缀时无需重算 Target 隐藏状态；
    4. 当外部熔断（如高并发 BS > max_spec_batch_size）回退到 CUDA Graph Decode 时，通过
       on_decode_step() 轻量累积 1-token 上下文，并发下降后可一步追平 Draft KV 并恢复投机。
    """

    def __init__(
        self,
        model: Qwen3DSparkDraftModel,
        max_prefix_cache_blocks: int = 64,
    ):
        self.model = model
        self.target_layer_ids = model.target_layer_ids
        self.max_prefix_cache_blocks = max(0, int(max_prefix_cache_blocks))
        self._states: dict[int, _DSparkSeqState] = {}
        self._prefix_ctx_cache: OrderedDict[int, torch.Tensor] = OrderedDict()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: str | torch.device = "cuda",
        dtype: Optional[torch.dtype] = None,
        max_prefix_cache_blocks: int = 64,
    ) -> "DSparkDrafter":
        model = Qwen3DSparkDraftModel.from_pretrained(model_path, device=device, dtype=dtype)
        return cls(model=model, max_prefix_cache_blocks=max_prefix_cache_blocks)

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
        """
        在单轮 Prefill（含全量 Prefill、Chunked Prefill、Prefix Cache 命中与抢占重算）后同步上下文。
        """
        ctx_chunk = self.model.project_target_hidden(target_hidden)  # [chunk_len, H]
        chunk_len = int(ctx_chunk.size(0))

        if start_offset == 0:
            state = _DSparkSeqState(
                past_kvs=None,
                pending_target_ctx=ctx_chunk,
                total_seen_tokens=chunk_len,
                aligned=True,
            )
            self._states[seq.seq_id] = state
            self._cache_completed_prefix_blocks(seq, ctx_chunk, block_manager)
            return

        existing = self._states.get(seq.seq_id)
        if (
            existing is not None
            and existing.aligned
            and existing.past_kvs is None
            and existing.total_seen_tokens == start_offset
        ):
            # Chunked Prefill 续接场景
            if existing.pending_target_ctx is None:
                existing.pending_target_ctx = ctx_chunk
            else:
                existing.pending_target_ctx = torch.cat([existing.pending_target_ctx, ctx_chunk], dim=0)
            existing.total_seen_tokens += chunk_len
            if existing.past_kvs is None:
                self._cache_completed_prefix_blocks(seq, existing.pending_target_ctx, block_manager)
            return

        # Prefix Cache 命中（或抢占后命中前缀缓存）：尝试从块级 Prefix Context Cache 拼回前半段上下文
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
                self._states[seq.seq_id] = _DSparkSeqState(
                    past_kvs=None,
                    pending_target_ctx=full_ctx,
                    total_seen_tokens=start_offset + chunk_len,
                    aligned=True,
                )
                self._cache_completed_prefix_blocks(seq, full_ctx, block_manager)
                reconstructed = True

        if not reconstructed:
            # 前缀隐藏状态已被逐出时安全退化：仅标记该请求不对齐并跳过投机，绝不崩溃
            self._states[seq.seq_id] = _DSparkSeqState(
                past_kvs=None,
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
        """在 Target 验证后仅保留已确认的 [0 .. num_accepted] 位置隐藏状态作为下一步输入。"""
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
        """当触发熔断回退到普通 Decode（含 CUDA Graph）时，轻量累积该步 1-token 的上下文。"""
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
        """请求完成时立即释放专属 Draft KV Cache，杜绝显存泄漏。"""
        self._states.pop(seq_id, None)

    def clear_all_states(self) -> None:
        self._states.clear()
        self._prefix_ctx_cache.clear()

    def get_draft_kv_len(self, seq_id: int) -> int:
        state = self._states.get(seq_id)
        if state is None or state.past_kvs is None:
            return 0
        return int(state.past_kvs[0][0].size(-2))

    def propose(self, seq: Sequence, max_k: int) -> DraftProposal:
        if max_k <= 0:
            return DraftProposal()
        state = self._states.get(seq.seq_id)
        if state is None or not state.aligned:
            return DraftProposal()

        start = seq.num_cached_tokens
        if state.total_seen_tokens != start:
            return DraftProposal()

        if state.pending_target_ctx is not None:
            target_ctx = state.pending_target_ctx.unsqueeze(0)  # [1, ctx_len, H]
        else:
            target_ctx = torch.empty(
                (1, 0, self.model.config.hidden_size),
                dtype=self.model.dtype,
                device=self.model.device,
            )

        draft_input_ids = torch.full(
            (1, self.model.block_size),
            self.model.mask_token_id,
            dtype=torch.long,
            device=self.model.device,
        )
        draft_input_ids[0, 0] = seq.last_token

        block_hidden, cropped_kvs = self.model.forward_draft_block(
            draft_input_ids=draft_input_ids,
            target_ctx=target_ctx,
            past_kvs=state.past_kvs,
            start=start,
        )
        # Draft KV 现已推进并裁剪至精确的 [0..start-1]，清空待消化上下文
        state.past_kvs = cropped_kvs
        state.pending_target_ctx = None

        token_ids, draft_probs, confidences = self.model.sample_block(
            block_hidden=block_hidden,
            anchor_token_id=seq.last_token,
            temperature=seq.temperature,
        )
        proposal = DraftProposal(
            token_ids=token_ids,
            draft_probs=draft_probs,
            confidences=confidences,
        )
        return proposal.truncate(min(max_k, self.model.block_size))
