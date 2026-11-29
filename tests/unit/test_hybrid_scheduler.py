import unittest
from types import SimpleNamespace

from nanovllm.engine.scheduler_factory import build_scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.experimental.schedulers.hybrid_scheduler import HybridScheduler
from nanovllm.sampling_params import SamplingParams
from tests.unit.test_block_manager import assert_block_manager_invariants


class TestHybridScheduler(unittest.TestCase):

    def setUp(self):
        self.old_block_size = Sequence.block_size
        Sequence.block_size = 4
        self.params = SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True)

    def tearDown(self):
        Sequence.block_size = self.old_block_size

    def make_config(self, **overrides):
        defaults = dict(
            scheduler_backend="hybrid",
            cache_eviction_policy="lru",
            max_num_seqs=4,
            max_num_batched_tokens=16,
            eos=-1,
            kvcache_block_size=4,
            num_kvcache_blocks=16,
            prefill_budget_mode="fixed",
            min_prefill_budget=4,
            max_prefill_budget=16,
            initial_prefill_budget=6,
            target_itl_ms=20.0,
            itl_ema_alpha=0.5,
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def test_factory_builds_hybrid_scheduler(self):
        sched = build_scheduler(self.make_config())
        self.assertIsInstance(sched, HybridScheduler)

    def test_decode_strict_priority_and_chunked_prefill_grouping(self):
        """
        在线 Decode 存在时，HybridScheduler 在同一 Step 返回独立的 decode_seqs 和 prefill_seqs，
        且 Prefill 受 initial_prefill_budget（6 Token）限制而被切分。
        """
        sched = HybridScheduler(self.make_config(initial_prefill_budget=6, max_num_batched_tokens=16))

        # 第 1 步：只有 A（短请求 4 token），无 Decode，走纯 Prefill
        seq_a = Sequence([1, 2, 3, 4], self.params)
        sched.add(seq_a)
        d1, p1 = sched.schedule_hybrid()
        self.assertEqual(d1, [])
        self.assertEqual(p1, [seq_a])
        self.assertEqual(seq_a.num_scheduled_tokens, 4)
        sched.postprocess(p1, [100], True)
        self.assertEqual(seq_a.status, SequenceStatus.RUNNING)

        # 第 2 步：新长请求 B（10 token）到达，A 正在 Decode -> 应同 Step 分组执行！
        seq_b = Sequence(list(range(10, 20)), self.params)
        sched.add(seq_b)
        d2, p2 = sched.schedule_hybrid()
        self.assertEqual(d2, [seq_a])
        self.assertEqual(p2, [seq_b])
        self.assertEqual(seq_a.num_scheduled_tokens, 1)
        self.assertFalse(seq_a.is_prefill)
        self.assertEqual(seq_b.num_scheduled_tokens, 6)  # 受 prefill_budget=6 限制
        self.assertTrue(seq_b.is_prefill)

        sched.postprocess(d2, [101], False)
        sched.postprocess(p2, [200], True)
        # B 尚未完成 Prefill，不产生输出且仍在 waiting
        self.assertEqual(seq_b.num_cached_tokens, 6)
        self.assertEqual(seq_b.num_completion_tokens, 0)
        self.assertEqual(len(sched.waiting), 1)

        # 第 3 步：A 继续 Decode，B 完成剩余 4 token 的 Prefill
        d3, p3 = sched.schedule_hybrid()
        self.assertEqual(d3, [seq_a])
        self.assertEqual(p3, [seq_b])
        self.assertEqual(seq_b.num_scheduled_tokens, 4)
        sched.postprocess(d3, [102], False)
        sched.postprocess(p3, [201], True)
        self.assertEqual(seq_b.status, SequenceStatus.RUNNING)
        self.assertEqual(seq_b.num_completion_tokens, 1)

        # 第 4 步：无等待 Prefill，A 和 B 同进纯 Decode 组（直接命中 CUDA Graph）
        d4, p4 = sched.schedule_hybrid()
        self.assertEqual(set(d4), {seq_a, seq_b})
        self.assertEqual(p4, [])

    def test_idle_prefill_uses_full_budget_without_artificial_cap(self):
        """无在线 Decode 时，Prefill 可使用全部全局 Token Budget，避免空载限速。"""
        sched = HybridScheduler(self.make_config(initial_prefill_budget=4, max_num_batched_tokens=16))
        seq = Sequence(list(range(12)), self.params)
        sched.add(seq)
        d, p = sched.schedule_hybrid()
        self.assertEqual(d, [])
        self.assertEqual(p, [seq])
        self.assertEqual(seq.num_scheduled_tokens, 12)

    def test_max_num_seqs_backpressure_and_adaptive_budget(self):
        """验证满槽位背压、自适应 ITL 预算收缩与紧显存抢占不变量。"""
        cfg = self.make_config(
            max_num_seqs=2,
            max_num_batched_tokens=16,
            num_kvcache_blocks=8,
            prefill_budget_mode="adaptive",
            min_prefill_budget=4,
            max_prefill_budget=16,
            initial_prefill_budget=8,
            target_itl_ms=15.0,
            itl_ema_alpha=1.0,
        )
        sched = HybridScheduler(cfg)
        s1 = Sequence([1, 2, 3], self.params)
        s2 = Sequence([4, 5, 6], self.params)
        s3 = Sequence([7, 8, 9, 10, 11, 12], self.params)
        sched.add(s1)
        sched.add(s2)

        d, p = sched.schedule_hybrid()
        self.assertEqual(d, [])
        self.assertEqual(p, [s1, s2])
        sched.postprocess(p, [10, 11], True)

        # 现在 2 个槽位都被 Decode 占满，s3 必须留在 waiting 等待背压释放
        sched.add(s3)
        d, p = sched.schedule_hybrid()
        self.assertEqual(len(d), 2)
        self.assertEqual(p, [])
        prev = [s.num_completion_tokens for s in d]
        sched.postprocess(d, [12, 13], False)
        sched.observe_step(d, prev, now=1.000, waiting_prefill=True)

        # 下一轮模拟 ITL = 30ms > target(15ms)，预算应收缩（8 -> int(8*0.8)=6）
        d, p = sched.schedule_hybrid()
        prev = [s.num_completion_tokens for s in d]
        sched.postprocess(d, [14, 15], False)
        sched.observe_step(d, prev, now=1.030, waiting_prefill=True)
        self.assertEqual(sched.controller.current_budget, 6)

        # 跑完所有请求并逐步校验 BlockManager 不变量
        step = 0
        while not sched.is_finished():
            d, p = sched.schedule_hybrid()
            assert_block_manager_invariants(self, sched.block_manager, 8)
            if d:
                sched.postprocess(d, [20 + step] * len(d), False)
            if p:
                sched.postprocess(p, [30 + step] * len(p), True)
            assert_block_manager_invariants(self, sched.block_manager, 8)
            step += 1
            self.assertLess(step, 50)

        self.assertEqual(len(sched.block_manager.used_block_ids), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
