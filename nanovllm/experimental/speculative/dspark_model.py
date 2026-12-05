from __future__ import annotations

from dataclasses import dataclass
import glob
import json
import os
from typing import Optional

from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class DSparkConfig:
    """
    DeepSeek DSpark (Qwen3DSparkModel) 配置对象。
    字段与 HuggingFace 官方 checkpoint（如 deepseek-ai/dspark_qwen3_4b_block7）的 config.json 严格对齐。
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 40960
    attention_bias: bool = False
    block_size: int = 7
    mask_token_id: int = 151669
    target_layer_ids: tuple[int, ...] = (1, 9, 17, 25, 33)
    markov_rank: int = 256
    markov_head_type: str = "vanilla"
    enable_confidence_head: bool = True
    confidence_head_with_markov: bool = True
    dtype: str = "bfloat16"

    @classmethod
    def from_dict(cls, data: dict) -> "DSparkConfig":
        rope_theta = data.get("rope_theta", None)
        if rope_theta is None:
            rope_params = data.get("rope_parameters") or data.get("rope_scaling") or {}
            rope_theta = rope_params.get("rope_theta", 1000000.0)

        head_dim = data.get("head_dim")
        if head_dim is None:
            head_dim = int(data["hidden_size"]) // int(data["num_attention_heads"])

        dtype_str = data.get("dtype") or data.get("torch_dtype") or "bfloat16"
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data["num_key_value_heads"]),
            head_dim=int(head_dim),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope_theta),
            max_position_embeddings=int(data.get("max_position_embeddings", 40960)),
            attention_bias=bool(data.get("attention_bias", False)),
            block_size=int(data.get("block_size", 7)),
            mask_token_id=int(data["mask_token_id"]),
            target_layer_ids=tuple(int(x) for x in data["target_layer_ids"]),
            markov_rank=int(data.get("markov_rank", 0)),
            markov_head_type=str(data.get("markov_head_type", "vanilla")),
            enable_confidence_head=bool(data.get("enable_confidence_head", False)),
            confidence_head_with_markov=bool(data.get("confidence_head_with_markov", False)),
            dtype=str(dtype_str),
        )

    @classmethod
    def from_json_file(cls, path: str) -> "DSparkConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_torch_dtype(self) -> torch.dtype:
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        return mapping.get(self.dtype.lower(), torch.bfloat16)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [B, H_q, q_len, D], k: [B, H_kv, ctx_len + q_len, D], cos/sin: [B, ctx_len + q_len, D]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (_rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class DSparkRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)


class DSparkRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float = 1000000.0):
        super().__init__()
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # inv_freq: [D/2], position_ids: [B, S]
        inv_freq_expanded = (
            self.inv_freq[None, :, None]
            .float()
            .expand(position_ids.shape[0], -1, 1)
            .to(position_ids.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=hidden_states.dtype)
        sin = emb.sin().to(dtype=hidden_states.dtype)
        return cos, sin


class DSparkAttention(nn.Module):
    """
    DSpark 双向块扩散注意力层：
    - Q 仅来自当前 Draft 块（[anchor, MASK, ..., MASK]，长度 block_size）；
    - K/V 由新增的 Target 隐藏状态上下文（ctx_len）与 Draft 块（block_size）拼接，再与历史 Draft KV 拼接；
    - 全块内使用非因果（is_causal=False）双向注意力，使所有 MASK 槽位在单次前向中互相看见并看到完整 Target 历史。
    """

    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = DSparkRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = DSparkRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden_states.shape[1]

        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_attention_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)

        if ctx_len > 0:
            k_ctx = self.k_proj(target_hidden_states)
            v_ctx = self.v_proj(target_hidden_states)
            k_noise = self.k_proj(hidden_states)
            v_noise = self.v_proj(hidden_states)
            k = torch.cat([k_ctx, k_noise], dim=1)
            v = torch.cat([v_ctx, v_noise], dim=1)
        else:
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)

        k = k.view(bsz, ctx_len + q_len, self.num_key_value_heads, self.head_dim)
        v = v.view(bsz, ctx_len + q_len, self.num_key_value_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=-2)
            v = torch.cat([past_kv[1], v], dim=-2)

        full_kv = (k, v)

        if self.num_key_value_groups > 1:
            try:
                attn_output = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scaling,
                    enable_gqa=True,
                )
            except TypeError:
                k_rep = k.repeat_interleave(self.num_key_value_groups, dim=1)
                v_rep = v.repeat_interleave(self.num_key_value_groups, dim=1)
                attn_output = F.scaled_dot_product_attention(
                    q,
                    k_rep,
                    v_rep,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scaling,
                )
        else:
            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scaling,
            )

        attn_output = attn_output.transpose(1, 2).reshape(
            bsz, q_len, self.num_attention_heads * self.head_dim
        )
        return self.o_proj(attn_output), full_kv


class DSparkMLP(nn.Module):
    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DSparkDecoderLayer(nn.Module):
    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.self_attn = DSparkAttention(config)
        self.mlp = DSparkMLP(config)
        self.input_layernorm = DSparkRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DSparkRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, new_kv = self.self_attn(
            hidden_states=hidden_states,
            target_hidden_states=target_hidden_states,
            position_embeddings=position_embeddings,
            past_kv=past_kv,
        )
        hidden_states = residual + attn_out
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states, new_kv


def _sample_step_token(
    step_logits: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    对单个位置 logits [B, V] 采样。
    Greedy（temperature <= 1e-4）跳过 softmax，避免大词表 FP32 显存带宽开销。
    """
    if temperature <= 1e-4:
        return torch.argmax(step_logits, dim=-1), None
    probs = F.softmax(step_logits.float() / temperature, dim=-1)
    token = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return token, probs


class VanillaMarkovHead(nn.Module):
    """低秩一阶马尔可夫修正头：logits_j = base_logits_j + W2(W1[prev_token_j])。"""

    def __init__(self, vocab_size: int, markov_rank: int):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)
        self.markov_w1 = nn.Embedding(self.vocab_size, self.markov_rank)
        self.markov_w2 = nn.Linear(self.markov_rank, self.vocab_size, bias=False)

    def get_prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w1(token_ids.long())

    def compute_step_bias(
        self,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del hidden_states
        return self.markov_w2(self.get_prev_embeddings(token_ids))

    def sample_block_tokens(
        self,
        base_logits: torch.Tensor,
        first_prev_token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, proposal_len = base_logits.shape[:2]
        if proposal_len == 0:
            empty = torch.empty(bsz, 0, dtype=torch.long, device=base_logits.device)
            return empty, None

        sampled_tokens: list[torch.Tensor] = []
        sampled_probs: list[torch.Tensor] = []
        prev_ids = first_prev_token_ids.long()
        for step_idx in range(proposal_len):
            step_hidden = None if hidden_states is None else hidden_states[:, step_idx, :]
            step_logits = base_logits[:, step_idx, :] + self.compute_step_bias(prev_ids, step_hidden)
            next_tok, probs = _sample_step_token(step_logits, temperature)
            sampled_tokens.append(next_tok)
            if probs is not None:
                sampled_probs.append(probs)
            prev_ids = next_tok

        tokens_tensor = torch.stack(sampled_tokens, dim=1)
        probs_tensor = torch.stack(sampled_probs, dim=1) if sampled_probs else None
        return tokens_tensor, probs_tensor


class GatedMarkovHead(VanillaMarkovHead):
    def __init__(self, vocab_size: int, markov_rank: int, hidden_size: int):
        super().__init__(vocab_size=vocab_size, markov_rank=markov_rank)
        self.gate_proj = nn.Linear(hidden_size + markov_rank, markov_rank)

    def compute_step_bias(
        self,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert hidden_states is not None
        prev_emb = self.get_prev_embeddings(token_ids)
        gate = torch.sigmoid(self.gate_proj(torch.cat([hidden_states, prev_emb], dim=-1))).to(
            dtype=prev_emb.dtype
        )
        return self.markov_w2(gate * prev_emb)


class RNNMarkovHead(VanillaMarkovHead):
    def __init__(self, vocab_size: int, markov_rank: int, hidden_size: int):
        super().__init__(vocab_size=vocab_size, markov_rank=markov_rank)
        self.joint_proj = nn.Linear(2 * markov_rank + hidden_size, 3 * markov_rank)

    def sample_block_tokens(
        self,
        base_logits: torch.Tensor,
        first_prev_token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        assert hidden_states is not None
        bsz, proposal_len = base_logits.shape[:2]
        if proposal_len == 0:
            empty = torch.empty(bsz, 0, dtype=torch.long, device=base_logits.device)
            return empty, None

        state = torch.zeros(
            bsz,
            self.markov_rank,
            device=base_logits.device,
            dtype=hidden_states.dtype,
        )
        sampled_tokens: list[torch.Tensor] = []
        sampled_probs: list[torch.Tensor] = []
        prev_ids = first_prev_token_ids.long()
        for step_idx in range(proposal_len):
            prev_emb = self.get_prev_embeddings(prev_ids)
            h_k = hidden_states[:, step_idx, :]
            proj = self.joint_proj(torch.cat([state, prev_emb, h_k], dim=-1))
            gate_raw, cand_raw, out_raw = proj.chunk(3, dim=-1)
            gate = torch.sigmoid(gate_raw)
            state = gate * state + (1.0 - gate) * torch.tanh(cand_raw)
            bias = self.markov_w2(torch.tanh(out_raw))
            step_logits = base_logits[:, step_idx, :] + bias
            next_tok, probs = _sample_step_token(step_logits, temperature)
            sampled_tokens.append(next_tok)
            if probs is not None:
                sampled_probs.append(probs)
            prev_ids = next_tok

        tokens_tensor = torch.stack(sampled_tokens, dim=1)
        probs_tensor = torch.stack(sampled_probs, dim=1) if sampled_probs else None
        return tokens_tensor, probs_tensor


class AcceptRatePredictor(nn.Module):
    """DSpark 置信度预测头：输出每个草稿位置的边际接受概率 logit。"""

    def __init__(self, input_dim: int):
        super().__init__()
        self.proj = nn.Linear(int(input_dim), 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features).squeeze(-1)


def _build_markov_head(config: DSparkConfig) -> Optional[VanillaMarkovHead]:
    if config.markov_rank <= 0:
        return None
    head_type = config.markov_head_type.lower()
    if head_type == "vanilla":
        return VanillaMarkovHead(config.vocab_size, config.markov_rank)
    if head_type == "gated":
        return GatedMarkovHead(config.vocab_size, config.markov_rank, config.hidden_size)
    if head_type == "rnn":
        return RNNMarkovHead(config.vocab_size, config.markov_rank, config.hidden_size)
    raise ValueError(f"Unsupported markov_head_type: {config.markov_head_type}")


class Qwen3DSparkDraftModel(nn.Module):
    """
    独立、零外部依赖的 DeepSeek Qwen3DSparkModel 推理实现。
    所有子模块与权重名称与官方 deepseek-ai/dspark_qwen3_*b_block7 safetensors 完全一致。
    """

    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.config = config
        self.target_layer_ids = tuple(config.target_layer_ids)
        self.block_size = int(config.block_size)
        self.mask_token_id = int(config.mask_token_id)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DSparkDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = DSparkRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DSparkRotaryEmbedding(config.head_dim, config.rope_theta)
        self.fc = nn.Linear(
            len(self.target_layer_ids) * config.hidden_size,
            config.hidden_size,
            bias=False,
        )
        self.hidden_norm = DSparkRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.markov_head = _build_markov_head(config)

        self.enable_confidence_head = bool(config.enable_confidence_head)
        self.confidence_head_with_markov = (
            bool(config.confidence_head_with_markov) if self.enable_confidence_head else False
        )
        self.confidence_head: Optional[AcceptRatePredictor] = None
        if self.enable_confidence_head:
            input_dim = config.hidden_size
            if self.confidence_head_with_markov:
                assert self.markov_head is not None
                input_dim += config.markov_rank
            self.confidence_head = AcceptRatePredictor(input_dim)

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    @torch.inference_mode()
    def project_target_hidden(self, target_hidden_states: torch.Tensor) -> torch.Tensor:
        """将 Target 多层拼接隐藏状态 [T, L*H] 压缩投影并归一化为 [T, H]。"""
        x = target_hidden_states.to(device=self.device, dtype=self.dtype)
        return self.hidden_norm(self.fc(x))

    @torch.inference_mode()
    def forward_draft_block(
        self,
        draft_input_ids: torch.Tensor,
        target_ctx: torch.Tensor,
        past_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]],
        start: int,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """
        执行一次 DSpark 双向块扩散前向，并立即对 Draft KV Cache 执行 crop(start)
        丢弃临时噪声块 KV，确保 Draft KV 永远只保留已确认的 Target 上下文 [0..start-1]。

        Args:
            draft_input_ids: [1, block_size]，首元素为 anchor_token，其余为 mask_token_id。
            target_ctx: [1, ctx_len, hidden_size]，已通过 project_target_hidden 的新增上下文。
            past_kvs: 每层历史 (k, v) 列表，k/v 形状 [1, H_kv, past_kv_len, D]。
            start: 当前已确认 Target 上下文长度（必须满足 past_kv_len + ctx_len == start）。
        """
        past_kv_len = 0 if past_kvs is None else int(past_kvs[0][0].size(-2))
        ctx_len = int(target_ctx.size(1))
        if past_kv_len + ctx_len != start:
            raise ValueError(
                f"DSpark KV alignment mismatch: past_kv_len({past_kv_len}) + ctx_len({ctx_len}) != start({start})"
            )

        hidden_states = self.embed_tokens(draft_input_ids)
        position_ids = torch.arange(
            past_kv_len,
            start + self.block_size,
            dtype=torch.long,
            device=hidden_states.device,
        ).unsqueeze(0)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        cropped_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            layer_past = None if past_kvs is None else past_kvs[idx]
            hidden_states, full_kv = layer(
                hidden_states=hidden_states,
                target_hidden_states=target_ctx,
                position_embeddings=position_embeddings,
                past_kv=layer_past,
            )
            # 核心机制：立刻裁剪掉尾部 block_size 个噪声槽位的 KV，避免任何回滚需求
            cropped_kvs.append((full_kv[0][:, :, :start, :].contiguous(), full_kv[1][:, :, :start, :].contiguous()))

        return self.norm(hidden_states), cropped_kvs

    @torch.inference_mode()
    def predict_confidence_probs(
        self,
        block_hidden: torch.Tensor,
        anchor_token_id: int,
        sampled_tokens: torch.Tensor,
    ) -> list[float]:
        """计算每个草稿位置的边际接受概率 c_i = sigmoid(confidence_head([h_i, W1[prev_i]]))。"""
        if self.confidence_head is None:
            return []
        if self.confidence_head_with_markov:
            assert self.markov_head is not None
            anchor = torch.tensor([[anchor_token_id]], dtype=torch.long, device=block_hidden.device)
            prev_ids = torch.cat([anchor, sampled_tokens[:, :-1]], dim=1)
            prev_emb = self.markov_head.get_prev_embeddings(prev_ids).to(dtype=block_hidden.dtype)
            features = torch.cat([block_hidden, prev_emb], dim=-1)
        else:
            features = block_hidden
        logits = self.confidence_head(features).float()
        return torch.sigmoid(logits[0]).tolist()

    @torch.inference_mode()
    def sample_block(
        self,
        block_hidden: torch.Tensor,
        anchor_token_id: int,
        temperature: float = 0.0,
    ) -> tuple[list[int], Optional[torch.Tensor], list[float]]:
        """
        基于块扩散隐藏状态生成完整草稿块（block_size 个 Token）、可选草稿分布与校准置信度。
        """
        base_logits = self.lm_head(block_hidden)
        first_prev = torch.tensor([anchor_token_id], dtype=torch.long, device=block_hidden.device)
        if self.markov_head is not None:
            sampled_tokens, draft_probs = self.markov_head.sample_block_tokens(
                base_logits=base_logits,
                first_prev_token_ids=first_prev,
                hidden_states=block_hidden,
                temperature=temperature,
            )
        else:
            if temperature <= 1e-4:
                sampled_tokens = torch.argmax(base_logits, dim=-1)
                draft_probs = None
            else:
                probs = F.softmax(base_logits.float() / temperature, dim=-1)
                flat = probs.reshape(-1, probs.size(-1))
                sampled_tokens = torch.multinomial(flat, num_samples=1).reshape(1, -1)
                draft_probs = probs

        confidences = self.predict_confidence_probs(block_hidden, anchor_token_id, sampled_tokens)
        token_list = sampled_tokens[0].tolist()
        probs_2d = draft_probs[0] if draft_probs is not None else None
        return token_list, probs_2d, confidences

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: str | torch.device = "cuda",
        dtype: Optional[torch.dtype] = None,
    ) -> "Qwen3DSparkDraftModel":
        """
        从本地目录或 HuggingFace Repo ID 加载官方 DSpark 权重。
        严格校对所有 safetensors 权重键，零静默丢失。
        """
        resolved_dir = model_path
        if not os.path.isdir(resolved_dir):
            from huggingface_hub import snapshot_download

            resolved_dir = snapshot_download(repo_id=model_path)

        config_path = os.path.join(resolved_dir, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"DSpark config.json not found in {resolved_dir}")
        config = DSparkConfig.from_json_file(config_path)
        target_dtype = dtype if dtype is not None else config.to_torch_dtype()

        model = cls(config)
        safetensor_files = sorted(glob.glob(os.path.join(resolved_dir, "*.safetensors")))
        if not safetensor_files:
            raise FileNotFoundError(f"No .safetensors files found in {resolved_dir}")

        state_dict: dict[str, torch.Tensor] = {}
        for sf_path in safetensor_files:
            state_dict.update(load_file(sf_path, device="cpu"))

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        # 仅允许非持久 buffer（如 inv_freq）缺失，其余参数必须严格匹配
        missing = [k for k in missing if not k.endswith(".inv_freq")]
        if missing or unexpected:
            raise RuntimeError(
                f"DSpark checkpoint key mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}"
            )

        model.to(device=device, dtype=target_dtype)
        model.eval()
        return model
