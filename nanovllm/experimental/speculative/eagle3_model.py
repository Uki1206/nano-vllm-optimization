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
class Eagle3Config:
    """
    EAGLE-3 (Eagle3LlamaForCausalLM) 配置对象。
    字段与官方 SafeAILab / Tencent AngelSlim（如 AngelSlim/Qwen3-4B_eagle3）的 config.json 严格对齐。
    """

    vocab_size: int
    draft_vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 40960
    attention_bias: bool = False
    num_target_layers: int = 36
    target_layer_ids: tuple[int, ...] = (1, 17, 32)
    norm_before_residual: bool = False
    norm_output: bool = False
    dtype: str = "bfloat16"

    @staticmethod
    def default_target_layer_ids(num_target_layers: int) -> tuple[int, ...]:
        """
        官方 EAGLE-3 / vLLM 默认捕获层（1-based HF hidden_states 索引为 (2, L//2, L-3)），
        转换为 nano-vLLM Qwen3Model 0-based DecoderLayer 输出索引即 (1, L//2 - 1, L - 4)。
        例如 Qwen3-4B (L=36) -> (1, 17, 32)。
        """
        return (1, num_target_layers // 2 - 1, num_target_layers - 4)

    @classmethod
    def from_dict(cls, data: dict, num_target_layers: Optional[int] = None) -> "Eagle3Config":
        rope_theta = data.get("rope_theta", None)
        if rope_theta is None:
            rope_params = data.get("rope_parameters") or data.get("rope_scaling") or {}
            rope_theta = rope_params.get("rope_theta", 1000000.0)

        head_dim = data.get("head_dim")
        if head_dim is None:
            head_dim = int(data["hidden_size"]) // int(data["num_attention_heads"])

        vocab_size = int(data["vocab_size"])
        draft_vocab_size = int(data.get("draft_vocab_size") or vocab_size)
        n_layers = int(
            num_target_layers
            or data.get("target_layer_count")
            or data.get("max_window_layers")
            or 36
        )

        eagle_cfg = data.get("eagle_config") or {}
        explicit_aux = eagle_cfg.get("eagle_aux_hidden_state_layer_ids")
        if explicit_aux:
            # vLLM/EAGLE3 config 中 aux layer IDs 按 1-based HF hidden_states 约定
            target_layer_ids = tuple(int(x) - 1 for x in explicit_aux)
        elif "target_layer_ids" in data:
            target_layer_ids = tuple(int(x) for x in data["target_layer_ids"])
        else:
            target_layer_ids = cls.default_target_layer_ids(n_layers)

        dtype_str = data.get("dtype") or data.get("torch_dtype") or "bfloat16"
        return cls(
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data["num_key_value_heads"]),
            head_dim=int(head_dim),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope_theta),
            max_position_embeddings=int(data.get("max_position_embeddings", 40960)),
            attention_bias=bool(data.get("attention_bias", False)),
            num_target_layers=n_layers,
            target_layer_ids=target_layer_ids,
            norm_before_residual=bool(data.get("norm_before_residual", False)),
            norm_output=bool(data.get("norm_output", False)),
            dtype=str(dtype_str),
        )

    @classmethod
    def from_json_file(cls, path: str, num_target_layers: Optional[int] = None) -> "Eagle3Config":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f), num_target_layers=num_target_layers)

    def to_torch_dtype(self) -> torch.dtype:
        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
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
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class Eagle3RMSNorm(nn.Module):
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


class Eagle3RotaryEmbedding(nn.Module):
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
        inv_freq_expanded = (
            self.inv_freq[None, :, None]
            .float()
            .expand(position_ids.shape[0], -1, 1)
            .to(position_ids.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=hidden_states.dtype), emb.sin().to(dtype=hidden_states.dtype)


class Eagle3Attention(nn.Module):
    """
    EAGLE-3 特征融合自回归注意力层：
    - 输入为 [RMSNorm(token_embed), RMSNorm(hidden_states)] 拼接后的 2*hidden_size 向量；
    - 采用 Llama 风格因果 GQA（无 Q/K Norm），配合增量 KV Cache 逐 Token 自回归循环 K 步。
    """

    def __init__(self, config: Eagle3Config):
        super().__init__()
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5

        qkv_in = 2 * config.hidden_size
        self.q_proj = nn.Linear(
            qkv_in, self.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            qkv_in, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            qkv_in, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

    def forward(
        self,
        combined_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len = combined_states.shape[:-1]

        q = self.q_proj(combined_states).view(bsz, q_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(combined_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(combined_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        past_len = 0
        if past_kv is not None:
            past_len = int(past_kv[0].size(-2))
            k = torch.cat([past_kv[0], k], dim=-2)
            v = torch.cat([past_kv[1], v], dim=-2)
        full_kv = (k, v)

        k_len = past_len + q_len
        if q_len == 1:
            attn_mask = None
            is_causal = False
        elif past_len == 0:
            attn_mask = None
            is_causal = True
        else:
            q_pos = torch.arange(past_len, k_len, device=q.device)[:, None]
            k_pos = torch.arange(k_len, device=q.device)[None, :]
            attn_mask = k_pos <= q_pos
            is_causal = False

        if self.num_key_value_groups > 1:
            try:
                attn_output = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    dropout_p=0.0,
                    is_causal=is_causal,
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
                    attn_mask=attn_mask,
                    dropout_p=0.0,
                    is_causal=is_causal,
                    scale=self.scaling,
                )
        else:
            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=is_causal,
                scale=self.scaling,
            )

        attn_output = attn_output.transpose(1, 2).reshape(
            bsz, q_len, self.num_attention_heads * self.head_dim
        )
        return self.o_proj(attn_output), full_kv


class Eagle3MLP(nn.Module):
    def __init__(self, config: Eagle3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3DecoderLayer(nn.Module):
    """官方 EAGLE-3 单层解码块（权重前缀 midlayer.*）。"""

    def __init__(self, config: Eagle3Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.norm_before_residual = config.norm_before_residual
        self.self_attn = Eagle3Attention(config)
        self.mlp = Eagle3MLP(config)
        self.input_layernorm = Eagle3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_norm = Eagle3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Eagle3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        e_norm = self.input_layernorm(input_embeds)
        if self.norm_before_residual:
            h_norm = self.hidden_norm(hidden_states)
            residual = h_norm
        else:
            residual = hidden_states
            h_norm = self.hidden_norm(hidden_states)

        combined = torch.cat([e_norm, h_norm], dim=-1)
        attn_out, new_kv = self.self_attn(combined, position_embeddings, past_kv=past_kv)
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states, new_kv


class Eagle3DraftModel(nn.Module):
    """
    独立、零外部依赖的 EAGLE-3 (Eagle3LlamaForCausalLM) 推理实现。
    权重名称与 AngelSlim/Qwen3-4B_eagle3（15 个张量，~436 MB）完全一致，并直接共享 Target 词嵌入表。
    """

    def __init__(self, config: Eagle3Config):
        super().__init__()
        self.config = config
        self.target_layer_ids = tuple(config.target_layer_ids)
        self.vocab_size = int(config.vocab_size)
        self.draft_vocab_size = int(config.draft_vocab_size)

        self.fc = nn.Linear(
            len(self.target_layer_ids) * config.hidden_size,
            config.hidden_size,
            bias=False,
        )
        self.midlayer = Eagle3DecoderLayer(config)
        self.norm = Eagle3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Eagle3RotaryEmbedding(config.head_dim, config.rope_theta)
        self.lm_head = nn.Linear(config.hidden_size, self.draft_vocab_size, bias=False)

        self.register_buffer("d2t", torch.zeros(self.draft_vocab_size, dtype=torch.long))
        self.register_buffer("t2d", torch.zeros(self.vocab_size, dtype=torch.bool))

        # 默认共享 Target embed_tokens（零额外 780 MB 显存），也兼容自带 embed_tokens 的权重
        self._own_embed_tokens: Optional[nn.Embedding] = None
        self._shared_embed_weight: Optional[torch.Tensor] = None
        self._draft_to_target_ids: Optional[torch.Tensor] = None

    @property
    def device(self) -> torch.device:
        return self.fc.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.fc.weight.dtype

    def bind_target_embed_weight(self, embed_weight: torch.Tensor) -> None:
        """绑定 Target 模型的 embed_tokens.weight（零拷贝共享）。"""
        self._shared_embed_weight = embed_weight

    def _get_draft_to_target_ids(self) -> torch.Tensor:
        if self._draft_to_target_ids is None or self._draft_to_target_ids.device != self.d2t.device:
            base = torch.arange(self.draft_vocab_size, dtype=torch.long, device=self.d2t.device)
            self._draft_to_target_ids = base + self.d2t
        return self._draft_to_target_ids

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._own_embed_tokens is not None:
            return self._own_embed_tokens(input_ids).to(dtype=self.dtype)
        if self._shared_embed_weight is None:
            raise RuntimeError("Eagle3DraftModel embed_tokens not bound to Target model.")
        return F.embedding(input_ids, self._shared_embed_weight).to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def project_target_hidden(self, target_hidden_states: torch.Tensor) -> torch.Tensor:
        """将 Target 3 层拼接隐藏状态 [T, 3*H] 投影为 [T, H]。"""
        x = target_hidden_states.to(device=self.device, dtype=self.dtype)
        return self.fc(x)

    @torch.inference_mode()
    def forward_step(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        执行一次 EAGLE-3 单层前向。

        Args:
            input_ids: [1, seq_len]，与 hidden_states 对齐的移位 Token ID。
            hidden_states: [1, seq_len, H]，已投影的 Target 上下文或上一步 pre-norm 输出。
            position_ids: [1, seq_len]。
            past_kv: 上一步单层 (k, v) 缓存。

        Returns:
            out_hidden: [1, seq_len, H]，pre-norm（或 norm_output=True 时 post-norm）隐藏状态。
            new_kv: 更新后的单层 (k, v)。
        """
        input_embeds = self.embed_input_ids(input_ids)
        pos_emb = self.rotary_emb(hidden_states, position_ids)
        hidden_prenorm, new_kv = self.midlayer(
            input_embeds=input_embeds,
            hidden_states=hidden_states,
            position_embeddings=pos_emb,
            past_kv=past_kv,
        )
        if self.config.norm_output:
            return self.norm(hidden_prenorm), new_kv
        return hidden_prenorm, new_kv

    @torch.inference_mode()
    def sample_next_token(
        self,
        hidden_prenorm: torch.Tensor,
        temperature: float = 0.0,
    ) -> tuple[int, Optional[torch.Tensor], float]:
        """
        从末尾位置隐藏状态 [1, 1, H] 采样下一个草稿 Token，完成 32K -> 152K 词表映射，
        并返回最大概率作为局部置信度供 ConfidenceVerificationScheduler 使用。
        """
        normed = hidden_prenorm if self.config.norm_output else self.norm(hidden_prenorm)
        draft_logits = self.lm_head(normed[:, -1, :]).squeeze(0)  # [draft_vocab_size]

        is_greedy = temperature <= 1e-4
        probs_32k = F.softmax(
            draft_logits.float() / (1.0 if is_greedy else temperature),
            dim=-1,
        )

        if is_greedy:
            draft_id = int(torch.argmax(draft_logits).item())
            conf = float(probs_32k[draft_id].item())
            draft_probs_full = None
        else:
            draft_id = int(torch.multinomial(probs_32k, num_samples=1).item())
            conf = float(probs_32k[draft_id].item())
            if self.draft_vocab_size != self.vocab_size:
                draft_probs_full = torch.zeros(
                    self.vocab_size, dtype=torch.float32, device=probs_32k.device
                )
                draft_probs_full.scatter_(0, self._get_draft_to_target_ids(), probs_32k)
            else:
                draft_probs_full = probs_32k

        if self.draft_vocab_size != self.vocab_size:
            target_id = draft_id + int(self.d2t[draft_id].item())
        else:
            target_id = draft_id
        return target_id, draft_probs_full, conf

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        num_target_layers: Optional[int] = None,
        device: str | torch.device = "cuda",
        dtype: Optional[torch.dtype] = None,
    ) -> "Eagle3DraftModel":
        resolved_dir = model_path
        if not os.path.isdir(resolved_dir):
            from huggingface_hub import snapshot_download

            resolved_dir = snapshot_download(repo_id=model_path)

        config_path = os.path.join(resolved_dir, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"EAGLE-3 config.json not found in {resolved_dir}")
        config = Eagle3Config.from_json_file(config_path, num_target_layers=num_target_layers)
        target_dtype = dtype if dtype is not None else config.to_torch_dtype()

        model = cls(config)
        safetensor_files = sorted(glob.glob(os.path.join(resolved_dir, "*.safetensors")))
        if not safetensor_files:
            raise FileNotFoundError(f"No .safetensors files found in {resolved_dir}")

        state_dict: dict[str, torch.Tensor] = {}
        for sf_path in safetensor_files:
            state_dict.update(load_file(sf_path, device="cpu"))

        # 若 checkpoint 自带 embed_tokens.weight 则加载，否则留待 bind_target_embed_weight 共享
        if "embed_tokens.weight" in state_dict:
            emb_w = state_dict.pop("embed_tokens.weight")
            model._own_embed_tokens = nn.Embedding(emb_w.size(0), emb_w.size(1))
            with torch.no_grad():
                model._own_embed_tokens.weight.copy_(emb_w)

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        allowed_missing = {"rotary_emb.inv_freq", "d2t", "t2d"}
        missing = [k for k in missing if k not in allowed_missing]
        if missing or unexpected:
            raise RuntimeError(
                f"EAGLE-3 checkpoint key mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}"
            )

        # 仅将浮点参数转换为目标精度，保持 d2t(int64) / t2d(bool) 原始整型/布尔类型
        model.to(device=device)
        for p in model.parameters():
            if p.is_floating_point():
                p.data = p.data.to(dtype=target_dtype)
        model.eval()
        return model
