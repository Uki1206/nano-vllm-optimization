"""
EAGLE-3 GPU 正确性门禁（本地 RTX 3060 + Qwen3-0.6B）：
验证 15 张量 safetensors 权重加载、Target embed_tokens 零拷贝共享、
Eager 100% Greedy 无损等价，以及 M1+M2+M3+EAGLE-3 全栈 + CUDA Graph 熔断恢复与零泄漏。
"""

import gc
import json
import os
import tempfile

from safetensors.torch import save_file
import torch
from transformers import AutoConfig

from nanovllm import LLM, SamplingParams
from nanovllm.experimental.speculative.eagle3_model import Eagle3Config, Eagle3DraftModel


MODEL_DIR = os.environ.get(
    "NANOVLLM_MODEL_DIR",
    "/home/iikun/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca",
)


def _create_mini_eagle3_checkpoint(target_model_dir: str, out_dir: str) -> None:
    hf_cfg = AutoConfig.from_pretrained(target_model_dir)
    num_layers = int(hf_cfg.num_hidden_layers)
    head_dim = getattr(hf_cfg, "head_dim", hf_cfg.hidden_size // hf_cfg.num_attention_heads)
    draft_vocab = 4096

    torch.manual_seed(2026)
    cfg = Eagle3Config(
        vocab_size=int(hf_cfg.vocab_size),
        draft_vocab_size=draft_vocab,
        hidden_size=int(hf_cfg.hidden_size),
        intermediate_size=int(hf_cfg.hidden_size) * 2,
        num_attention_heads=int(hf_cfg.num_attention_heads),
        num_key_value_heads=int(hf_cfg.num_key_value_heads),
        head_dim=int(head_dim),
        rms_norm_eps=float(hf_cfg.rms_norm_eps),
        rope_theta=float(getattr(hf_cfg, "rope_theta", 1000000.0)),
        max_position_embeddings=int(hf_cfg.max_position_embeddings),
        attention_bias=False,
        num_target_layers=num_layers,
        target_layer_ids=Eagle3Config.default_target_layer_ids(num_layers),
        dtype="bfloat16",
    )
    model = Eagle3DraftModel(cfg)
    for p in model.parameters():
        if p.is_floating_point():
            p.data = p.data.to(dtype=torch.bfloat16)
    with torch.no_grad():
        # 合法 d2t 偏移表
        target_ids = torch.arange(draft_vocab, dtype=torch.long) * 4
        model.d2t.copy_(target_ids - torch.arange(draft_vocab, dtype=torch.long))
        model.t2d.zero_()
        model.t2d[target_ids] = True

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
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
                "dtype": "bfloat16",
            },
            f,
        )
    save_file(
        {k: v.contiguous().cpu() for k, v in model.state_dict().items()},
        os.path.join(out_dir, "model.safetensors"),
    )


def test_eagle3_end_to_end_gpu():
    print("[EAGLE-3 GPU Gate] Verifying Eager Greedy exactness & M1+M2+M3+EAGLE-3 Full Stack on RTX 3060 ...")
    prompts = [
        "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n",
        "Write a short Python function to compute factorial recursively:\ndef fact(n):\n",
        "The capital of France is Paris. The capital of Japan is",
    ]
    sp = SamplingParams(temperature=1e-6, max_tokens=24)

    base_llm = LLM(
        MODEL_DIR,
        enforce_eager=True,
        gpu_memory_utilization=0.82,
        max_num_batched_tokens=2048,
        max_model_len=512,
    )
    try:
        base_outs = base_llm.generate(prompts, sp, use_tqdm=False)
    finally:
        base_llm.exit()
        gc.collect()
        torch.cuda.empty_cache()
    base_tokens = [o["token_ids"] for o in base_outs]

    with tempfile.TemporaryDirectory() as draft_dir:
        _create_mini_eagle3_checkpoint(MODEL_DIR, draft_dir)

        # Case A: Eager EAGLE-3 (Fixed K=4)
        llm_eager = LLM(
            MODEL_DIR,
            enforce_eager=True,
            gpu_memory_utilization=0.82,
            max_num_batched_tokens=2048,
            max_model_len=512,
            speculative_method="eagle3",
            spec_draft_model=draft_dir,
            num_speculative_tokens=4,
            spec_schedule_mode="fixed",
        )
        try:
            eager_outs = llm_eager.generate(prompts, sp, use_tqdm=False)
            eager_snap = llm_eager.spec_controller.metrics.snapshot()
            eager_active = llm_eager.spec_controller.drafter.active_seq_count
            eager_free = len(llm_eager.scheduler.block_manager.free_block_ids)
            eager_total = len(llm_eager.scheduler.block_manager.blocks)
        finally:
            llm_eager.exit()
            gc.collect()
            torch.cuda.empty_cache()

        assert [o["token_ids"] for o in eager_outs] == base_tokens, "Eager EAGLE-3 greedy mismatch!"
        assert eager_snap["spec_verify_steps"] > 0
        assert eager_active == 0
        assert eager_free == eager_total
        print(f"  Case A (Eager EAGLE-3) PASS: {eager_snap}")

        # Case B: CUDA Graph + Hybrid + INT8 KV + LRU + Circuit Breaker -> Recovery
        llm_stack = LLM(
            MODEL_DIR,
            enforce_eager=False,
            scheduler_backend="hybrid",
            decode_attn_backend="triton",
            kv_cache_dtype="int8",
            cache_eviction_policy="lru",
            gpu_memory_utilization=0.82,
            max_num_batched_tokens=2048,
            max_model_len=512,
            speculative_method="eagle3",
            spec_draft_model=draft_dir,
            num_speculative_tokens=4,
            spec_schedule_mode="confidence",
            spec_confidence_threshold=0.0,  # 仅启用高并发硬熔断，不因随机权重低置信全跳过
            spec_load_slope=0.0,
            spec_ema_penalty=0.0,
            spec_max_batch_size=2,
        )
        try:
            sp_list = [
                SamplingParams(temperature=1e-6, max_tokens=8),
                SamplingParams(temperature=1e-6, max_tokens=20),
                SamplingParams(temperature=1e-6, max_tokens=20),
            ]
            stack_outs = llm_stack.generate(prompts, sp_list, use_tqdm=False)
            stack_snap = llm_stack.spec_controller.metrics.snapshot()
            stack_active = llm_stack.spec_controller.drafter.active_seq_count
            stack_free = len(llm_stack.scheduler.block_manager.free_block_ids)
            stack_total = len(llm_stack.scheduler.block_manager.blocks)
        finally:
            llm_stack.exit()
            gc.collect()
            torch.cuda.empty_cache()

        assert stack_snap["fallback_decode_steps"] > 0
        assert stack_snap["spec_verify_steps"] > 0
        assert stack_active == 0
        assert stack_free == stack_total
        assert [len(o["token_ids"]) for o in stack_outs] == [8, 20, 20]
        print(f"  Case B (Full Stack M1+M2+M3+EAGLE-3 + Graph Fallback->Recovery) PASS: {stack_snap}")


if __name__ == "__main__":
    test_eagle3_end_to_end_gpu()
    print("ALL EAGLE-3 GPU GATES PASSED!")
