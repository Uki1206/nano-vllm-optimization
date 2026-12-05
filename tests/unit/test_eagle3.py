import json
import os
import tempfile
import unittest

from safetensors.torch import save_file
import torch

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.experimental.speculative.eagle3_drafter import Eagle3Drafter
from nanovllm.experimental.speculative.eagle3_model import Eagle3Config, Eagle3DraftModel
from nanovllm.sampling_params import SamplingParams


def _mini_eagle3_config() -> Eagle3Config:
    return Eagle3Config(
        vocab_size=64,
        draft_vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        max_position_embeddings=512,
        attention_bias=False,
        num_target_layers=12,
        target_layer_ids=(1, 5, 8),
        dtype="float32",
    )


def _init_d2t(model: Eagle3DraftModel) -> None:
    # 将 32 个 draft token ID 映射到 64 词表中的偶数位置 (0, 2, 4, ..., 62)
    with torch.no_grad():
        target_ids = torch.arange(0, 64, 2, dtype=torch.long)
        draft_ids = torch.arange(32, dtype=torch.long)
        model.d2t.copy_(target_ids - draft_ids)
        model.t2d.zero_()
        model.t2d[target_ids] = True


def test_eagle3_checkpoint_keys_default_layers_and_roundtrip():
    assert Eagle3Config.default_target_layer_ids(36) == (1, 17, 32)
    assert Eagle3Config.default_target_layer_ids(28) == (1, 13, 24)

    torch.manual_seed(42)
    cfg = _mini_eagle3_config()
    model = Eagle3DraftModel(cfg).eval()
    _init_d2t(model)
    shared_emb = torch.randn(cfg.vocab_size, cfg.hidden_size)
    model.bind_target_embed_weight(shared_emb)

    keys = set(model.state_dict().keys())
    expected_15_keys = {
        "d2t",
        "t2d",
        "fc.weight",
        "lm_head.weight",
        "norm.weight",
        "midlayer.input_layernorm.weight",
        "midlayer.hidden_norm.weight",
        "midlayer.post_attention_layernorm.weight",
        "midlayer.self_attn.q_proj.weight",
        "midlayer.self_attn.k_proj.weight",
        "midlayer.self_attn.v_proj.weight",
        "midlayer.self_attn.o_proj.weight",
        "midlayer.mlp.gate_proj.weight",
        "midlayer.mlp.up_proj.weight",
        "midlayer.mlp.down_proj.weight",
    }
    assert expected_15_keys == keys, f"Key mismatch: {keys ^ expected_15_keys}"

    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "architectures": ["Eagle3LlamaForCausalLM"],
                    "vocab_size": cfg.vocab_size,
                    "draft_vocab_size": cfg.draft_vocab_size,
                    "hidden_size": cfg.hidden_size,
                    "intermediate_size": cfg.intermediate_size,
                    "num_hidden_layers": 1,
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "rms_norm_eps": cfg.rms_norm_eps,
                    "rope_theta": cfg.rope_theta,
                    "max_position_embeddings": cfg.max_position_embeddings,
                    "attention_bias": False,
                    "dtype": "float32",
                },
                f,
            )
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(tmpdir, "model.safetensors"))
        reloaded = Eagle3DraftModel.from_pretrained(tmpdir, num_target_layers=12, device="cpu", dtype=torch.float32)
        reloaded.bind_target_embed_weight(shared_emb)

    assert reloaded.target_layer_ids == (1, 5, 8)
    assert reloaded.d2t.dtype == torch.int64
    assert reloaded.t2d.dtype == torch.bool

    h_in = torch.randn(6, 3 * cfg.hidden_size)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    pos = torch.arange(6, dtype=torch.long).unsqueeze(0)
    out_a, _ = model.forward_step(ids, model.project_target_hidden(h_in).unsqueeze(0), pos)
    out_b, _ = reloaded.forward_step(ids, reloaded.project_target_hidden(h_in).unsqueeze(0), pos)
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_eagle3_incremental_stable_kv_and_d2t_sampling():
    """验证分两步增量更新 stable_kv 与一次性从头前向数值严格一致，且 d2t 映射分布合法。"""
    torch.manual_seed(7)
    cfg = _mini_eagle3_config()
    model = Eagle3DraftModel(cfg).eval()
    _init_d2t(model)
    model.bind_target_embed_weight(torch.randn(cfg.vocab_size, cfg.hidden_size))

    full_ids = torch.randint(0, cfg.vocab_size, (1, 11), dtype=torch.long)
    full_h = model.project_target_hidden(torch.randn(11, 3 * cfg.hidden_size)).unsqueeze(0)

    # 增量两步：[0:8] -> [8:11]
    _, kv_8 = model.forward_step(
        full_ids[:, :8], full_h[:, :8, :], torch.arange(0, 8).unsqueeze(0), past_kv=None
    )
    out_inc, kv_11 = model.forward_step(
        full_ids[:, 8:11], full_h[:, 8:11, :], torch.arange(8, 11).unsqueeze(0), past_kv=kv_8
    )

    # 一次性全量 [0:11]
    out_ref, kv_ref = model.forward_step(
        full_ids, full_h, torch.arange(0, 11).unsqueeze(0), past_kv=None
    )

    assert torch.allclose(out_inc, out_ref[:, 8:11, :], atol=1e-5)
    assert torch.allclose(kv_11[0], kv_ref[0], atol=1e-5)
    assert torch.allclose(kv_11[1], kv_ref[1], atol=1e-5)

    # 验证 d2t 映射：所有采样出的 target_id 均落在偶数位，且随机采样分布和为 1
    tok_g, probs_g, conf_g = model.sample_next_token(out_inc[:, -1:, :], temperature=0.0)
    assert tok_g % 2 == 0 and 0 <= tok_g < 64
    assert probs_g is None
    assert 0.0 < conf_g <= 1.0

    tok_s, probs_s, conf_s = model.sample_next_token(out_inc[:, -1:, :], temperature=0.8)
    assert tok_s % 2 == 0 and 0 <= tok_s < 64
    assert probs_s is not None and probs_s.shape == (64,)
    assert abs(float(probs_s.sum().item()) - 1.0) < 1e-5
    assert float(probs_s[1::2].sum().item()) == 0.0  # 未映射的奇数词表位置概率必须为 0


def test_eagle3_drafter_chunked_prefix_cache_and_fallback():
    torch.manual_seed(99)
    cfg = _mini_eagle3_config()
    model = Eagle3DraftModel(cfg).eval()
    _init_d2t(model)
    model.bind_target_embed_weight(torch.randn(cfg.vocab_size, cfg.hidden_size))
    drafter = Eagle3Drafter(model=model, max_prefix_cache_blocks=8)

    Sequence.block_size = 4
    bm = BlockManager(num_blocks=16, block_size=4)
    feat_dim = 3 * cfg.hidden_size

    # 1. Chunked Prefill == Single-shot Prefill
    prompt = [1, 2, 3, 4, 5, 6]
    hidden_full = torch.randn(6, feat_dim)

    seq_full = Sequence(list(prompt), SamplingParams(temperature=1e-6, max_tokens=16))
    seq_full.block_table = [bm._allocate_block(), bm._allocate_block()]
    seq_full.num_scheduled_tokens = 6
    bm.hash_blocks(seq_full)
    seq_full.num_cached_tokens = 6
    seq_full.append_token(10)
    drafter.on_prefill_complete(seq_full, hidden_full, start_offset=0, block_manager=bm)
    prop_full = drafter.propose(seq_full, max_k=5)

    seq_chunk = Sequence(list(prompt), SamplingParams(temperature=1e-6, max_tokens=16))
    drafter.on_prefill_complete(seq_chunk, hidden_full[:3], start_offset=0, block_manager=None)
    drafter.on_prefill_complete(seq_chunk, hidden_full[3:], start_offset=3, block_manager=None)
    seq_chunk.num_cached_tokens = 6
    seq_chunk.append_token(10)
    prop_chunk = drafter.propose(seq_chunk, max_k=5)
    assert prop_full.token_ids == prop_chunk.token_ids
    assert len(prop_full.token_ids) == 5
    assert drafter.get_draft_kv_len(seq_full.seq_id) == 6  # 临时 4 步投机 KV 已丢弃，stable_kv == 6

    # 2. Prefix Cache 命中重建
    seq_hit = Sequence([1, 2, 3, 4, 9, 8], SamplingParams(temperature=1e-6, max_tokens=16))
    hit_blocks = bm.can_allocate(seq_hit)
    assert hit_blocks == 1
    bm.allocate(seq_hit, hit_blocks)
    tail_hidden = torch.randn(2, feat_dim)
    seq_hit.num_scheduled_tokens = 2
    bm.hash_blocks(seq_hit)
    seq_hit.num_cached_tokens = 6
    seq_hit.append_token(12)
    drafter.on_prefill_complete(seq_hit, tail_hidden, start_offset=4, block_manager=bm)
    prop_hit = drafter.propose(seq_hit, max_k=5)
    assert len(prop_hit.token_ids) == 5
    assert drafter.get_draft_kv_len(seq_hit.seq_id) == 6

    # 3. 熔断回退普通 Decode 累积 1-token 上下文后再恢复投机
    seq_hit.num_cached_tokens = 7
    seq_hit.append_token(14)
    drafter.on_decode_step(seq_hit, torch.randn(1, feat_dim))
    prop_after = drafter.propose(seq_hit, max_k=5)
    assert len(prop_after.token_ids) == 5
    assert drafter.get_draft_kv_len(seq_hit.seq_id) == 7

    for s in (seq_full, seq_chunk, seq_hit):
        drafter.on_seq_finished(s.seq_id)
    assert drafter.active_seq_count == 0


class TestEagle3(unittest.TestCase):
    def test_checkpoint_keys_default_layers_and_roundtrip(self):
        test_eagle3_checkpoint_keys_default_layers_and_roundtrip()

    def test_incremental_stable_kv_and_d2t_sampling(self):
        test_eagle3_incremental_stable_kv_and_d2t_sampling()

    def test_drafter_chunked_prefix_cache_and_fallback(self):
        test_eagle3_drafter_chunked_prefix_cache_and_fallback()
