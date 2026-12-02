from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.experimental.schedulers.budget_controller import PrefillBudgetController


class HybridScheduler(Scheduler):
    """
    Decode-first + Token-Budget 驱动的分组混合调度器（Hybrid Graph + Eager）。

    设计目标：解决 Unified Varlen 混合批次被迫关闭 CUDA Graph（enforce_eager=True）的性能短板。
    在一个调度周期（Engine Step）内，将请求拆分为两组串行执行：
    1. Decode 组（严格优先，受 max_num_seqs 与全局预算约束）：走 is_prefill=False 路径，
       直接复用已录制的 Decode CUDA Graph Bucket（极低 CPU Dispatch 开销）；
    2. Chunked Prefill 组（使用剩余预算，并受 fixed / adaptive PrefillBudgetController 约束）：
       走 is_prefill=True 变长 Eager 路径，把长 Prompt 切成受控 Chunk，防止阻塞在线 Decode。
    """

    def __init__(self, config: Config):
        super().__init__(config)
        if self.max_num_seqs < 1 or self.max_num_batched_tokens < 1:
            raise ValueError("max_num_seqs and max_num_batched_tokens must be positive")

        maximum = config.max_prefill_budget
        if maximum is None:
            maximum = self.max_num_batched_tokens
        initial = config.initial_prefill_budget
        if initial is None:
            initial = maximum
        if config.prefill_budget_mode not in ("fixed", "adaptive"):
            raise ValueError("prefill_budget_mode must be fixed or adaptive")
        if not 1 <= config.min_prefill_budget <= initial <= maximum <= self.max_num_batched_tokens:
            raise ValueError("invalid prefill budget bounds")

        self.mode = config.prefill_budget_mode
        self.controller = PrefillBudgetController(
            config.min_prefill_budget,
            maximum,
            initial,
            config.target_itl_ms,
            config.itl_ema_alpha,
        )
        self.last_prefill_budget = initial
        self.last_token_times: dict[int, float] = {}

    def _schedule_decode_group(self, max_decode_seqs: int, remaining: int) -> tuple[list[Sequence], int]:
        decode_seqs: list[Sequence] = []
        while self.running and len(decode_seqs) < max_decode_seqs and remaining > 0:
            seq = self.running.popleft()
            # 只抢占尚未选入本轮的 running 请求，避免释放本轮已调度请求的物理块
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                decode_seqs.append(seq)
                remaining -= 1

        # 放回队尾轮转，避免高并发时仅靠前请求获得机会
        self.running.extend(decode_seqs)
        return decode_seqs, remaining

    def _schedule_prefill_group(self, max_prefill_seqs: int, prefill_budget: int) -> list[Sequence]:
        prefill_seqs: list[Sequence] = []
        remaining = prefill_budget

        while self.waiting and len(prefill_seqs) < max_prefill_seqs and remaining > 0:
            seq = self.waiting[0]
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                self.block_manager.allocate(seq, num_cached_blocks)

            num_tokens = seq.num_tokens - seq.num_cached_tokens
            assert num_tokens > 0
            seq.is_prefill = True
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            remaining -= seq.num_scheduled_tokens

            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:  # 完成prefill
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)

            prefill_seqs.append(seq)

        return prefill_seqs

    def schedule_hybrid(self) -> tuple[list[Sequence], list[Sequence]]:
        self.last_prefill_budget = self.controller.current_budget
        remaining = self.max_num_batched_tokens

        # 1. Decode 严格优先
        decode_seqs, remaining = self._schedule_decode_group(self.max_num_seqs, remaining)

        # 2. 用剩余槽位与预算调度 Chunked Prefill
        # 当有在线 Decode 时应用 prefill_budget 上限保护 Decode ITL；
        # 若当前无任何在线 Decode，允许使用全部剩余全局预算避免空转限速。
        max_prefill_seqs = self.max_num_seqs - len(decode_seqs)
        prefill_budget = min(remaining, self.last_prefill_budget) if decode_seqs else remaining
        prefill_seqs = self._schedule_prefill_group(max_prefill_seqs, prefill_budget)

        if not decode_seqs and not prefill_seqs:
            raise RuntimeError("No request can be scheduled; check KV cache capacity")

        return decode_seqs, prefill_seqs

    def observe_step(self, decode_seqs: list[Sequence], previous_counts: list[int], now: float, waiting_prefill: bool):
        itls_ms = []
        for seq, previous_count in zip(decode_seqs, previous_counts):
            if seq.num_completion_tokens > previous_count:
                last_time = self.last_token_times.get(seq.seq_id)
                if last_time is not None:
                    itls_ms.append((now - last_time) * 1000.0)
                self.last_token_times[seq.seq_id] = now
            if seq.is_finished:
                self.last_token_times.pop(seq.seq_id, None)

        if self.mode == "adaptive" and itls_ms:
            self.controller.observe_itl(max(itls_ms), waiting_prefill)
