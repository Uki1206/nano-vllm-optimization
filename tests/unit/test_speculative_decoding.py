import unittest
from types import SimpleNamespace

import torch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.experimental.speculative.base import BaseDrafter, DraftProposal
from nanovllm.experimental.speculative.ngram_drafter import NgramDrafter
from nanovllm.experimental.speculative.rejection_sampler import verify_draft_tokens
from nanovllm.experimental.speculative.spec_runner import SpeculativeDecodeController
from nanovllm.experimental.speculative.verification_scheduler import ConfidenceVerificationScheduler
from nanovllm.sampling_params import SamplingParams
from tests.unit.test_block_manager import assert_block_manager_invariants


class FixedDrafter(BaseDrafter):
    def __init__(self, proposals: list[DraftProposal]):
        self.proposals = list(proposals)
        self.idx = 0

    def propose(self, seq: Sequence, max_k: int) -> DraftProposal:
        p = self.proposals[self.idx % len(self.proposals)]
        self.idx += 1
        return p.truncate(max_k)


class MockVerifyRunner:
    """按预设的每步输出目标 Token 序列构造确定性 Target Logits。"""

    def __init__(self, vocab_size: int, next_tokens_fn):
        self.vocab_size = vocab_size
        self.next_tokens_fn = next_tokens_fn

    def call(self, method_name: str, seqs: list[Sequence]):
        assert method_name == "run_verify"
        out = []
        for seq in seqs:
            n = seq.num_scheduled_tokens
            targets = self.next_tokens_fn(seq, n)
            logits = torch.full((n, self.vocab_size), -10.0)
            for row, tok in enumerate(targets):
                logits[row, tok] = 10.0
            out.append(logits)
        return out


class TestSpeculativeDecodingCore(unittest.TestCase):

    def setUp(self):
        self.old_block_size = Sequence.block_size
        Sequence.block_size = 4
        self.params = SamplingParams(temperature=1e-5, max_tokens=64, ignore_eos=True)

    def tearDown(self):
        Sequence.block_size = self.old_block_size

    def test_ngram_drafter_longest_and_most_recent_match(self):
        drafter = NgramDrafter(min_ngram=2, max_ngram=4, base_decay=0.9)
        # 历史中 [10, 11, 12] 出现两次：早期接 [99, 98]，近期接 [20, 21, 22]
        seq = Sequence([10, 11, 12, 99, 98, 10, 11, 12, 20, 21, 22, 10, 11, 12], self.params)
        prop = drafter.propose(seq, max_k=3)
        self.assertEqual(prop.token_ids, [20, 21, 22])
        self.assertEqual(len(prop.confidences), 3)
        self.assertGreater(prop.confidences[0], prop.confidences[1])
        self.assertGreater(prop.confidences[1], prop.confidences[2])

        # 无匹配返回空提案
        no_match = Sequence([1, 2, 3, 4, 5, 6], self.params)
        self.assertEqual(drafter.propose(no_match, max_k=4).token_ids, [])

    def test_greedy_rejection_sampler_cases(self):
        V = 20
        # 场景 1：全部 3 个草稿命中 + 1 个 bonus
        logits = torch.full((4, V), -5.0)
        for i, tok in enumerate([5, 6, 7, 8]):
            logits[i, tok] = 5.0
        res = verify_draft_tokens(logits, [5, 6, 7], temperature=1e-5)
        self.assertEqual(res.num_accepted, 3)
        self.assertEqual(res.all_emitted_tokens, [5, 6, 7, 8])

        # 场景 2：第 0 个命中、第 1 个拒绝（修正为 12）
        res2 = verify_draft_tokens(logits, [5, 9, 7], temperature=1e-5)
        self.assertEqual(res2.num_accepted, 1)
        self.assertEqual(res2.all_emitted_tokens, [5, 6])

        # 场景 3：第 0 个即拒绝
        res3 = verify_draft_tokens(logits, [1, 2, 3], temperature=1e-5)
        self.assertEqual(res3.num_accepted, 0)
        self.assertEqual(res3.all_emitted_tokens, [5])

    def test_stochastic_rejection_sampler_preserves_target_distribution(self):
        """
        蒙特卡洛分布无损性检验（20,000 次采样）：
        故意让草稿分布 q 与目标分布 p 严重偏离，验证接受-拒绝采样首 Token 边缘分布严格收敛于 p。
        """
        p = torch.tensor([0.35, 0.25, 0.15, 0.12, 0.08, 0.05], dtype=torch.float32)
        q = torch.tensor([0.05, 0.10, 0.40, 0.05, 0.30, 0.10], dtype=torch.float32)
        target_logits = torch.log(p).unsqueeze(0).repeat(2, 1)  # [2, 6]
        draft_probs = q.unsqueeze(0)                            # [1, 6]

        gen = torch.Generator().manual_seed(20261204)
        counts = torch.zeros(6, dtype=torch.float32)
        trials = 20000
        draft_samples = torch.multinomial(q, num_samples=trials, replacement=True, generator=gen).tolist()
        for d in draft_samples:
            res = verify_draft_tokens(
                target_logits=target_logits,
                draft_tokens=[d],
                temperature=1.0,
                draft_probs=draft_probs,
                generator=gen,
            )
            first_tok = res.accepted_tokens[0] if res.num_accepted > 0 else res.bonus_token
            counts[first_tok] += 1.0

        empirical = counts / trials
        max_diff = (empirical - p).abs().max().item()
        self.assertLess(max_diff, 0.015, f"Distribution diverged: empirical={empirical.tolist()} vs p={p.tolist()}")

    def test_dspark_confidence_and_load_aware_truncation(self):
        sched = ConfidenceVerificationScheduler(
            max_spec_tokens=4,
            mode="confidence",
            base_threshold=0.45,
            load_slope=0.08,
            max_spec_batch_size=6,
            ema_alpha=0.5,
        )
        # 累积存活概率：0.90, 0.72, 0.504, 0.302
        prop = DraftProposal(token_ids=[1, 2, 3, 4], confidences=[0.90, 0.80, 0.70, 0.60])

        # 低并发 BS=1 -> theta=0.45 -> 保留前 3 个（0.504 >= 0.45, 0.302 < 0.45）
        self.assertEqual(sched.select_verify_length(prop, active_batch_size=1, hard_limit=4), 3)
        # 中并发 BS=4 -> theta=0.45 + 0.24 = 0.69 -> 截断至前 2 个（0.72 >= 0.69, 0.504 < 0.69）
        self.assertEqual(sched.select_verify_length(prop, active_batch_size=4, hard_limit=4), 2)
        # 超并发 BS=7 > max_spec_batch_size(6) -> 直接熔断 k_eff=0
        self.assertEqual(sched.select_verify_length(prop, active_batch_size=7, hard_limit=4), 0)

        # 低接受率反馈收紧阈值（连续 0% 接受率 -> EMA 下降 -> 阈值抬高）
        sched.observe_batch(total_verified=4, total_accepted=0)
        sched.observe_batch(total_verified=4, total_accepted=0)
        self.assertLess(
            sched.select_verify_length(prop, active_batch_size=1, hard_limit=4),
            3,
        )

    def test_paged_kv_rollback_stress_zero_leak_across_block_boundaries(self):
        """
        100+ 轮跨物理块边界（block_size=4）的事务预留与原子回滚压测，
        覆盖全拒绝、部分接受、全部接受、草稿内提前 EOS 以及 LRU/Baseline 双后端。
        """
        for policy in ("baseline", "lru"):
            with self.subTest(policy=policy):
                num_blocks = 12
                cfg = SimpleNamespace(
                    max_num_seqs=4,
                    max_num_batched_tokens=64,
                    max_model_len=128,
                    eos=19,
                    kvcache_block_size=4,
                    num_kvcache_blocks=num_blocks,
                    cache_eviction_policy=policy,
                    num_speculative_tokens=4,
                    spec_schedule_mode="fixed",
                    spec_confidence_threshold=0.45,
                    spec_load_slope=0.06,
                    spec_max_batch_size=8,
                )
                scheduler = Scheduler(cfg)
                # 轮流提出 4 个草稿，故意触发跨 4-token 块边界后的拒绝回滚
                drafter = FixedDrafter([
                    DraftProposal(token_ids=[2, 3, 4, 5], confidences=[0.9] * 4),
                    DraftProposal(token_ids=[1, 1, 1, 1], confidences=[0.9] * 4),
                    DraftProposal(token_ids=[6, 7, 19, 8], confidences=[0.9] * 4),  # 含 EOS=19
                ])
                controller = SpeculativeDecodeController(cfg, drafter)

                step_counter = [0]

                def mock_target_tokens(seq, n):
                    # 交替制造：0 接受（触发最大回滚）、2 接受、全接受（含 EOS 测试）
                    mode = step_counter[0] % 3
                    step_counter[0] += 1
                    if mode == 0:
                        return [10] * n  # 全部拒绝 -> 必然回滚新分出的尾部物理块
                    if mode == 1:
                        return [2, 3, 11, 11, 11][:n]  # 部分接受
                    return [6, 7, 19, 8, 9][:n]  # 接受含 EOS=19

                runner = MockVerifyRunner(vocab_size=24, next_tokens_fn=mock_target_tokens)

                # 连续跑 12 条请求（总计 >100 次投机验证与回滚），每步严查不变量
                for req_i in range(12):
                    sp = SamplingParams(
                        temperature=1e-5,
                        max_tokens=15,
                        ignore_eos=(req_i % 2 == 0),  # 一半忽略 EOS 跑满长度，一半在草稿内提前 EOS
                    )
                    seq = Sequence([1, 2, 3], sp)  # 初始 3 token，第 1 步验证 +4 token 立即跨越 block_size=4 边界！
                    scheduler.add(seq)
                    # Prefill 步
                    seqs, is_prefill = scheduler.schedule()
                    self.assertTrue(is_prefill)
                    scheduler.postprocess(seqs, [4], True)
                    assert_block_manager_invariants(self, scheduler.block_manager, num_blocks)

                    # Decode / Speculative Verify 循环
                    while not scheduler.is_finished():
                        dseqs, is_p = scheduler.schedule()
                        self.assertFalse(is_p)
                        emitted = controller.step_decode(dseqs, scheduler, runner)
                        if emitted is None:
                            scheduler.postprocess(dseqs, [5] * len(dseqs), False)
                        assert_block_manager_invariants(self, scheduler.block_manager, num_blocks)

                # 全部结束后零块泄漏，且确实触发了大量物理块回滚
                self.assertEqual(len(scheduler.block_manager.used_block_ids), 0)
                self.assertEqual(len(scheduler.block_manager.free_block_ids), num_blocks)
                self.assertGreater(controller.metrics.rollback_blocks_freed, 0)
                self.assertGreater(controller.metrics.spec_verify_steps, 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
