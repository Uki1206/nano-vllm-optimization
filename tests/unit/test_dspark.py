import json
import os
import tempfile
import unittest

from safetensors.torch import save_file
import torch

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.experimental.speculative.calibration import compute_confidence_calibration
from nanovllm.experimental.speculative.dspark_drafter import DSparkDrafter
from nanovllm.experimental.speculative.dspark_model import (
    DSparkConfig,
    Qwen3DSparkDraftModel,
)
from nanovllm.experimental.speculative.verification_scheduler import (
    ConfidenceVerificationScheduler,
)
from nanovllm.sampling_params import SamplingParams


def _mini_config(markov_head_type: str = "vanilla", enable_conf: bool = True) -> DSparkConfig:
    return DSparkConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        max_position_embeddings=512,
        attention_bias=False,
        block_size=7,
        mask_token_id=63,
        target_layer_ids=(0, 2, 4),
        markov_rank=16,
        markov_head_type=markov_head_type,
        enable_confidence_head=enable_conf,
        confidence_head_with_markov=enable_conf,
        dtype="float32",
    )


def test_dspark_checkpoint_keys_and_roundtrip():
    torch.manual_seed(42)
    cfg = _mini_config()
    model = Qwen3DSparkDraftModel(cfg).eval()

    keys = set(model.state_dict().keys())
    expected_keys = {
        "embed_tokens.weight",
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "lm_head.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
        "confidence_head.proj.weight",
        "confidence_head.proj.bias",
        "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.v_proj.weight",
        "layers.0.self_attn.o_proj.weight",
        "layers.0.self_attn.q_norm.weight",
        "layers.0.self_attn.k_norm.weight",
        "layers.0.mlp.gate_proj.weight",
        "layers.0.mlp.up_proj.weight",
        "layers.0.mlp.down_proj.weight",
    }
    assert expected_keys.issubset(keys)

    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "architectures": ["Qwen3DSparkModel"],
                    "vocab_size": cfg.vocab_size,
                    "hidden_size": cfg.hidden_size,
                    "intermediate_size": cfg.intermediate_size,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "rms_norm_eps": cfg.rms_norm_eps,
                    "rope_theta": cfg.rope_theta,
                    "max_position_embeddings": cfg.max_position_embeddings,
                    "attention_bias": cfg.attention_bias,
                    "block_size": cfg.block_size,
                    "mask_token_id": cfg.mask_token_id,
                    "target_layer_ids": list(cfg.target_layer_ids),
                    "markov_rank": cfg.markov_rank,
                    "markov_head_type": cfg.markov_head_type,
                    "enable_confidence_head": cfg.enable_confidence_head,
                    "confidence_head_with_markov": cfg.confidence_head_with_markov,
                    "dtype": "float32",
                },
                f,
            )
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(tmpdir, "model.safetensors"))

        reloaded = Qwen3DSparkDraftModel.from_pretrained(tmpdir, device="cpu", dtype=torch.float32)

    target_h = torch.randn(10, len(cfg.target_layer_ids) * cfg.hidden_size)
    ctx_a = model.project_target_hidden(target_h).unsqueeze(0)
    ctx_b = reloaded.project_target_hidden(target_h).unsqueeze(0)
    assert torch.allclose(ctx_a, ctx_b, atol=1e-6)

    draft_ids = torch.full((1, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
    draft_ids[0, 0] = 5
    out_a, _ = model.forward_draft_block(draft_ids, ctx_a, None, start=10)
    out_b, _ = reloaded.forward_draft_block(draft_ids, ctx_b, None, start=10)
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_dspark_incremental_kv_crop_exact_equivalence():
    """
    验证：Step1 (start=10 -> crop(10)) + Step2 (增量 3 个 token -> start=13)
    与一次性从头传入全部 13 个上下文 token 的输出数值严格一致。
    """
    torch.manual_seed(7)
    cfg = _mini_config()
    model = Qwen3DSparkDraftModel(cfg).eval()

    full_hidden = torch.randn(13, len(cfg.target_layer_ids) * cfg.hidden_size)
    full_ctx = model.project_target_hidden(full_hidden).unsqueeze(0)  # [1, 13, H]

    # Step 1: 消化前 10 个上下文，并 crop(10) 丢弃噪声 KV
    draft_ids_1 = torch.full((1, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
    draft_ids_1[0, 0] = 11
    _, kvs_10 = model.forward_draft_block(draft_ids_1, full_ctx[:, :10, :], None, start=10)
    assert all(k.size(-2) == 10 and v.size(-2) == 10 for k, v in kvs_10)

    # Step 2: 增量消化 [10:13]，得到 start=13 时的块输出
    draft_ids_2 = torch.full((1, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
    draft_ids_2[0, 0] = 23
    inc_out, kvs_13 = model.forward_draft_block(draft_ids_2, full_ctx[:, 10:13, :], kvs_10, start=13)
    assert all(k.size(-2) == 13 and v.size(-2) == 13 for k, v in kvs_13)

    # 对照：无历史 KV，一次性传入 [0:13]
    ref_out, ref_kvs = model.forward_draft_block(draft_ids_2, full_ctx, None, start=13)

    assert torch.allclose(inc_out, ref_out, atol=1e-5), (inc_out - ref_out).abs().max().item()
    for (k1, v1), (k2, v2) in zip(kvs_13, ref_kvs):
        assert torch.allclose(k1, k2, atol=1e-5)
        assert torch.allclose(v1, v2, atol=1e-5)


def test_dspark_markov_variants_and_sampling():
    torch.manual_seed(123)
    for head_type in ("vanilla", "gated", "rnn"):
        cfg = _mini_config(markov_head_type=head_type, enable_conf=True)
        model = Qwen3DSparkDraftModel(cfg).eval()
        block_hidden = torch.randn(1, cfg.block_size, cfg.hidden_size)

        toks_g, probs_g, confs_g = model.sample_block(block_hidden, anchor_token_id=3, temperature=0.0)
        assert len(toks_g) == cfg.block_size
        assert probs_g is None  # Greedy 跳过大词表 softmax
        assert len(confs_g) == cfg.block_size
        assert all(0.0 < c < 1.0 for c in confs_g)

        toks_s, probs_s, confs_s = model.sample_block(block_hidden, anchor_token_id=3, temperature=0.8)
        assert len(toks_s) == cfg.block_size
        assert probs_s is not None and probs_s.shape == (cfg.block_size, cfg.vocab_size)
        assert torch.allclose(probs_s.sum(dim=-1), torch.ones(cfg.block_size), atol=1e-5)
        assert len(confs_s) == cfg.block_size


def test_dspark_drafter_chunked_prefill_prefix_cache_and_fallback():
    torch.manual_seed(99)
    cfg = _mini_config()
    model = Qwen3DSparkDraftModel(cfg).eval()
    drafter = DSparkDrafter(model=model, max_prefix_cache_blocks=8)

    Sequence.block_size = 4
    bm = BlockManager(num_blocks=16, block_size=4)
    feat_dim = len(cfg.target_layer_ids) * cfg.hidden_size

    # 1. 验证 Chunked Prefill 与单次 Prefill 产生完全等价的提案
    prompt = [1, 2, 3, 4, 5, 6]
    hidden_full = torch.randn(6, feat_dim)

    seq_full = Sequence(list(prompt), SamplingParams(temperature=1e-6, max_tokens=16))
    seq_full.block_table = [bm._allocate_block(), bm._allocate_block()]
    seq_full.num_scheduled_tokens = 6
    bm.hash_blocks(seq_full)
    seq_full.num_cached_tokens = 6
    seq_full.append_token(10)
    drafter.on_prefill_complete(seq_full, hidden_full, start_offset=0, block_manager=bm)
    prop_full = drafter.propose(seq_full, max_k=7)

    seq_chunk = Sequence(list(prompt), SamplingParams(temperature=1e-6, max_tokens=16))
    drafter.on_prefill_complete(seq_chunk, hidden_full[:3], start_offset=0, block_manager=None)
    drafter.on_prefill_complete(seq_chunk, hidden_full[3:], start_offset=3, block_manager=None)
    seq_chunk.num_cached_tokens = 6
    seq_chunk.append_token(10)
    prop_chunk = drafter.propose(seq_chunk, max_k=7)
    assert prop_full.token_ids == prop_chunk.token_ids
    assert all(abs(a - b) < 1e-5 for a, b in zip(prop_full.confidences, prop_chunk.confidences))

    # 2. 验证 M1 Prefix Cache 命中场景：seq_hit 复用 block 0 ([1,2,3,4]) 的前缀隐藏状态
    seq_hit = Sequence([1, 2, 3, 4, 9, 8], SamplingParams(temperature=1e-6, max_tokens=16))
    hit_blocks = bm.can_allocate(seq_hit)
    assert hit_blocks == 1
    bm.allocate(seq_hit, hit_blocks)
    assert seq_hit.num_cached_tokens == 4
    tail_hidden = torch.randn(2, feat_dim)
    seq_hit.num_scheduled_tokens = 2
    bm.hash_blocks(seq_hit)
    seq_hit.num_cached_tokens = 6
    seq_hit.append_token(12)
    drafter.on_prefill_complete(seq_hit, tail_hidden, start_offset=4, block_manager=bm)
    prop_hit = drafter.propose(seq_hit, max_k=7)
    assert len(prop_hit.token_ids) == 7
    assert drafter.get_draft_kv_len(seq_hit.seq_id) == 6

    # 3. 验证熔断回退普通 Decode 后累积 1-token 上下文，再恢复投机完全对齐
    dec_hidden = torch.randn(1, feat_dim)
    seq_hit.num_cached_tokens = 7
    seq_hit.append_token(15)
    drafter.on_decode_step(seq_hit, dec_hidden)
    prop_after_fallback = drafter.propose(seq_hit, max_k=7)
    assert len(prop_after_fallback.token_ids) == 7
    assert drafter.get_draft_kv_len(seq_hit.seq_id) == 7

    # 4. 验证完成释放零泄漏
    for s in (seq_full, seq_chunk, seq_hit):
        drafter.on_seq_finished(s.seq_id)
    assert drafter.active_seq_count == 0


def test_scheduler_confidence_modes_and_calibration_metrics():
    from nanovllm.experimental.speculative.base import DraftProposal

    prop = DraftProposal(token_ids=[1, 2, 3, 4], confidences=[0.8, 0.8, 0.8, 0.5])

    # cumprod: 0.8 -> 0.64 -> 0.512 -> 0.256; threshold=0.60 => k=2
    sched_cum = ConfidenceVerificationScheduler(
        max_spec_tokens=4,
        mode="confidence",
        base_threshold=0.60,
        load_slope=0.0,
        confidence_mode="cumprod",
    )
    assert sched_cum.select_verify_length(prop, active_batch_size=1, hard_limit=4) == 2

    # per_pos: [0.8, 0.8, 0.8, 0.5] >= 0.60 => k=3
    sched_pos = ConfidenceVerificationScheduler(
        max_spec_tokens=4,
        mode="confidence",
        base_threshold=0.60,
        load_slope=0.0,
        confidence_mode="per_pos",
    )
    assert sched_pos.select_verify_length(prop, active_batch_size=1, hard_limit=4) == 3
    assert sched_pos.should_skip_batch(9) is True
    assert sched_pos.should_skip_batch(8) is False

    # 校准指标验证：完美预测应得高 AUROC 与低 ECE
    records = [
        ([0.95, 0.95, 0.20], 2),
        ([0.95, 0.20, 0.20], 1),
        ([0.10, 0.10, 0.10], 0),
        ([0.95, 0.95, 0.95], 3),
    ]
    cal = compute_confidence_calibration(records, num_bins=10)
    assert cal["num_proposals"] == 4
    assert cal["auc_mean"] >= 0.95
    assert cal["ece_mean"] < 0.15


class TestDSpark(unittest.TestCase):
    def test_checkpoint_keys_and_roundtrip(self):
        test_dspark_checkpoint_keys_and_roundtrip()

    def test_incremental_kv_crop_exact_equivalence(self):
        test_dspark_incremental_kv_crop_exact_equivalence()

    def test_markov_variants_and_sampling(self):
        test_dspark_markov_variants_and_sampling()

    def test_drafter_chunked_prefill_prefix_cache_and_fallback(self):
        test_dspark_drafter_chunked_prefill_prefix_cache_and_fallback()

    def test_scheduler_confidence_modes_and_calibration_metrics(self):
        test_scheduler_confidence_modes_and_calibration_metrics()
