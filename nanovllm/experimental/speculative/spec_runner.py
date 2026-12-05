from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.experimental.speculative.base import BaseDrafter, DraftProposal, SpeculativeMetrics
from nanovllm.experimental.speculative.dspark_drafter import DSparkDrafter
from nanovllm.experimental.speculative.eagle3_drafter import Eagle3Drafter
from nanovllm.experimental.speculative.ngram_drafter import NgramDrafter
from nanovllm.experimental.speculative.rejection_sampler import verify_draft_tokens
from nanovllm.experimental.speculative.verification_scheduler import ConfidenceVerificationScheduler


def build_drafter(config: Config) -> BaseDrafter | None:
    method = getattr(config, "speculative_method", None)
    if method is None:
        return None
    if method == "ngram":
        return NgramDrafter(
            min_ngram=config.spec_ngram_min,
            max_ngram=config.spec_ngram_max,
        )
    if method == "dspark":
        assert config.spec_draft_model is not None
        return DSparkDrafter.from_pretrained(config.spec_draft_model)
    if method == "eagle3":
        assert config.spec_draft_model is not None
        num_target_layers = getattr(config.hf_config, "num_hidden_layers", None)
        return Eagle3Drafter.from_pretrained(
            config.spec_draft_model,
            num_target_layers=num_target_layers,
        )
    raise ValueError(f"Unknown speculative_method: {method}")


class SpeculativeDecodeController:
    """
    投机解码运行时控制器：串联 Drafter 提案、DSpark 风格置信度+负载感知截断、
    KV Cache 事务预留、Target 并行验证、无损接受-拒绝采样与 Paged KV 原子回滚。
    """

    def __init__(self, config: Config, drafter: BaseDrafter):
        self.config = config
        self.drafter = drafter
        self.max_spec_tokens = config.num_speculative_tokens
        self.verification_scheduler = ConfidenceVerificationScheduler(
            max_spec_tokens=config.num_speculative_tokens,
            mode=config.spec_schedule_mode,
            base_threshold=config.spec_confidence_threshold,
            load_slope=config.spec_load_slope,
            max_spec_batch_size=config.spec_max_batch_size,
            confidence_mode=getattr(config, "spec_confidence_mode", "cumprod"),
            ema_penalty_weight=getattr(config, "spec_ema_penalty", 0.6),
        )
        self.metrics = SpeculativeMetrics()
        self.calibration_records: list[tuple[list[float], int]] | None = None

    def enable_calibration_tracking(self, enabled: bool = True) -> None:
        """开启后记录每次验证的 (per_pos_confidences, num_accepted)，用于离线计算 ECE/AUROC/Brier。"""
        self.calibration_records = [] if enabled else None

    def on_prefill_step(
        self,
        seqs: list[Sequence],
        per_seq_hidden,
        start_offsets: list[int],
        block_manager,
    ) -> None:
        if per_seq_hidden is None:
            for seq in seqs:
                if seq.is_finished:
                    self.drafter.on_seq_finished(seq.seq_id)
            return
        for seq, hidden, start_offset in zip(seqs, per_seq_hidden, start_offsets):
            self.drafter.on_prefill_complete(seq, hidden, start_offset, block_manager)
            if seq.is_finished:
                self.drafter.on_seq_finished(seq.seq_id)

    def on_fallback_decode_step(self, seqs: list[Sequence], per_seq_hidden) -> None:
        if per_seq_hidden is None:
            for seq in seqs:
                if seq.is_finished:
                    self.drafter.on_seq_finished(seq.seq_id)
            return
        for seq, hidden in zip(seqs, per_seq_hidden):
            if seq.is_finished:
                self.drafter.on_seq_finished(seq.seq_id)
            else:
                self.drafter.on_decode_step(seq, hidden)

    def cleanup(self) -> None:
        self.drafter.clear_all_states()
        if hasattr(self.drafter, "model"):
            del self.drafter.model

    def step_decode(self, decode_seqs: list[Sequence], scheduler, model_runner) -> int | None:
        """
        尝试对本轮 decode_seqs 执行一次投机验证步。

        Returns:
            None: 所有请求本轮均未提出有效草稿（或触发高并发/低置信熔断），
                  调用方直接零开销回退到普通 Decode（可命中 CUDA Graph）。
            int: 本轮实际产出的总 Token 数（>= len(decode_seqs)），且所有状态更新与
                 KV Cache 提交/回滚已在本方法内原子完成。
        """
        self.metrics.total_decode_steps += 1
        active_bs = len(decode_seqs)

        # 0. 高并发熔断快路径：避免在触发硬熔断时白跑神经网络 Drafter 前向
        if self.verification_scheduler.should_skip_batch(active_bs):
            self.metrics.fallback_decode_steps += 1
            return None

        block_manager = scheduler.block_manager
        block_size = block_manager.block_size
        available_free = len(block_manager.free_block_ids)

        plans: list[tuple[Sequence, int, DraftProposal, int]] = []  # 预演执行计划清单:[请求对象， 草稿器原始提议的长度（截断前）， 经过置信度截断 + 显存防 OOM 收缩后的最终草稿，  容纳这些草稿需要额外申请的物理 KV 显存块数 ]
        any_draft = False

        # 1. 逐请求提案 + DSpark 置信度/负载截断 + 显存容量约束检查
        for seq in decode_seqs:
            # 计算硬限制：保证接受全部 K + 1 个也不超过 max_tokens / max_model_len
            rem_gen = seq.max_tokens - seq.num_completion_tokens - 1    # 剩余生成额度，留出 1 个 bonus token 空间
            rem_ctx = self.config.max_model_len - seq.num_tokens        # 上下文长度上限
            hard_limit = max(0, min(self.max_spec_tokens, rem_gen, rem_ctx))

            # 先调 drafter.propose() 拿原始草稿，再交由 verification_scheduler.select_verify_length() 根据并发度和置信度算出 k_eff
            raw_prop = self.drafter.propose(seq, hard_limit) if hard_limit > 0 else DraftProposal()
            raw_k = len(raw_prop.token_ids)
            k_eff = self.verification_scheduler.select_verify_length(raw_prop, active_bs, hard_limit)

            # 检查额外需要的物理 KV 块，不足时自动收缩 k_eff 避免 OOM/抢占
            cur_len = seq.num_tokens
            cur_blocks = len(seq.block_table)
            extra_blocks = 0
            while k_eff > 0:
                needed_blocks = (cur_len + k_eff + block_size - 1) // block_size
                extra_blocks = max(0, needed_blocks - cur_blocks)
                if extra_blocks <= available_free:
                    break
                k_eff -= 1
            else:
                extra_blocks = 0

            available_free -= extra_blocks  # 批次内预扣：available_free -= extra_blocks，防止 Batch 里靠前的请求把空闲显存超额许诺给靠后的请求。
            prop = raw_prop.truncate(k_eff)
            if k_eff > 0:
                any_draft = True
            plans.append((seq, raw_k, prop, extra_blocks))

        # 2. 零开销快路径：无任何有效草稿时直接回退到普通 CUDA Graph Decode
        if not any_draft:
            self.metrics.fallback_decode_steps += 1
            return None

        self.metrics.spec_verify_steps += 1

        # 3. 事务预留物理块并临时追加草稿 Token
        orig_lens: list[int] = []
        for seq, _, prop, extra_blocks in plans:
            orig_lens.append(seq.num_tokens)
            if extra_blocks > 0:
                block_manager.allocate_extra_blocks(seq, extra_blocks)
            if prop.token_ids:
                seq.token_ids.extend(prop.token_ids)
                seq.num_tokens += len(prop.token_ids)
                seq.last_token = seq.token_ids[-1]
            # 本轮需送入 Target 的总 Query 数 = 1 个未缓存锚点 + K 个草稿 Token
            seq.num_scheduled_tokens = len(prop.token_ids) + 1

        # 4. Target 单次前向并行验证全部 sum(K_i + 1) 个位置
        logits_per_seq = model_runner.call("run_verify", decode_seqs)
        hidden_per_seq = getattr(model_runner, "last_captured_hidden", None)

        # 5. 无损接受-拒绝采样 + Paged KV Cache 事务提交与原子回滚
        total_emitted = 0
        batch_verified = 0
        batch_accepted = 0

        for seq_idx, ((seq, raw_k, prop, _), orig_len, seq_logits) in enumerate(
            zip(plans, orig_lens, logits_per_seq)
        ):
            k = len(prop.token_ids)
            res = verify_draft_tokens(
                target_logits=seq_logits,
                draft_tokens=prop.token_ids,
                temperature=seq.temperature,
                draft_probs=prop.draft_probs,
            )
            m = res.num_accepted

            # 5.1 截断被拒绝的 (k - m) 个草稿 Token
            valid_cached_len = orig_len + m
            if k > m:
                del seq.token_ids[valid_cached_len:]
                seq.num_tokens = valid_cached_len
                seq.last_token = seq.token_ids[-1]

            # 5.2 原子回滚多分配的尾部物理 KV 块（严格恢复到 ceil(valid_cached_len / block_size)）
            target_blocks = (valid_cached_len + block_size - 1) // block_size
            freed_blocks = block_manager.rollback_blocks(seq, target_blocks)

            # 5.3 仅对已确认接受的完整块登记 Prefix Cache Hash，更新 num_cached_tokens
            seq.num_scheduled_tokens = m + 1
            block_manager.hash_blocks(seq)
            seq.num_cached_tokens = valid_cached_len
            seq.num_scheduled_tokens = 0

            # 5.4 检查被接受的草稿 Token 中是否提前出现 EOS，如果接受的草稿中途就出现了结束符，立刻截断 EOS 之后的多余 Token，释放全部 KV 块并结束请求（此时连 bonus_token 也不再追加）
            finished_early = False
            emitted_count = m + 1
            if not seq.ignore_eos and scheduler.eos != -1:
                for idx, tok in enumerate(res.accepted_tokens):
                    if tok == scheduler.eos:
                        keep_len = orig_len + idx + 1
                        del seq.token_ids[keep_len:]
                        seq.num_tokens = keep_len
                        seq.last_token = seq.token_ids[-1]
                        emitted_count = idx + 1
                        seq.status = SequenceStatus.FINISHED
                        block_manager.deallocate(seq)
                        scheduler.running.remove(seq)
                        finished_early = True
                        break

            # 5.5 未提前结束时，把修正/奖励词追加到末尾，并检查是否命中 EOS 或达到 max_tokens
            if not finished_early:
                seq.append_token(res.bonus_token)
                if (
                    (not seq.ignore_eos and res.bonus_token == scheduler.eos)
                    or seq.num_completion_tokens >= seq.max_tokens
                ):
                    seq.status = SequenceStatus.FINISHED
                    block_manager.deallocate(seq)
                    scheduler.running.remove(seq)

            if self.calibration_records is not None and k > 0 and prop.confidences:
                self.calibration_records.append((list(prop.confidences[:k]), m))

            if seq.is_finished:
                self.drafter.on_seq_finished(seq.seq_id)
            elif hidden_per_seq is not None:
                self.drafter.on_verify_complete(seq, hidden_per_seq[seq_idx], m)

            total_emitted += emitted_count
            batch_verified += k
            batch_accepted += m
            self.metrics.record_verification(
                raw_k=raw_k,
                verified_k=k,
                accepted=m,
                emitted=emitted_count,
                freed_blocks=freed_blocks,
            )

        self.verification_scheduler.observe_batch(batch_verified, batch_accepted)
        return total_emitted
