import math
import torch


INT8_QMAX = 127.0
SCALE_EPS = 1e-6


def quantize_kv_int8_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对称 Per-Token Per-Head INT8 量化参考实现（PyTorch）。

    Args:
        x: [..., head_dim]（例如 [N, H_kv, D]）
    Returns:
        q: 与 x 同形状的 torch.int8，范围 [-127, 127]
        scale: 形状 x.shape[:-1] 的 torch.float16，使 dequant(q, scale) ≈ x
    """
    x_f32 = x.float()
    amax = x_f32.abs().amax(dim=-1)
    scale_f32 = torch.clamp(amax / INT8_QMAX, min=SCALE_EPS)
    scale_f16 = scale_f32.to(torch.float16)
    # 与 Kernel 保持一致：用真正落盘的 FP16 scale 量化，避免 scale 舍入引入额外偏差
    scale_effective = scale_f16.float().clamp_min(SCALE_EPS)
    q = torch.clamp(torch.round(x_f32 / scale_effective.unsqueeze(-1)), -INT8_QMAX, INT8_QMAX).to(torch.int8)
    return q, scale_f16


def dequantize_kv_int8_ref(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """对称 Per-Token Per-Head INT8 反量化参考实现。"""
    return (q.float() * scale.float().unsqueeze(-1)).to(out_dtype)


def compute_kv_quant_error(ref: torch.Tensor, approx: torch.Tensor) -> dict[str, float]:
    """
    计算量化/反量化重建误差指标（Max Abs / Mean Abs / SQNR dB / Cosine）。
    
    Args:
        ref: 原始张量
        approx: 量化再反量化后的重建张量
    """
    ref_f = ref.float()
    approx_f = approx.float()
    diff = (ref_f - approx_f).abs()
    signal_power = (ref_f ** 2).mean().item()
    noise_power = ((ref_f - approx_f) ** 2).mean().item()
    sqnr_db = 10.0 * math.log10(signal_power / max(noise_power, 1e-12))
    cos = torch.nn.functional.cosine_similarity(
        ref_f.reshape(1, -1), approx_f.reshape(1, -1)
    ).item()
    return {
        "max_abs_err": diff.max().item(),
        "mean_abs_err": diff.mean().item(),
        "sqnr_db": sqnr_db,
        "cosine_similarity": cos,
    }


def kv_bytes_per_token(num_layers: int, num_kv_heads: int, head_dim: int, dtype_itemsize: int, kv_cache_dtype: str) -> int:
    """精确计算单 Token 跨全部层的 KV Cache 显存字节数（含 INT8 Scale 缓冲）。"""
    if kv_cache_dtype == "int8":
        # 每层每个 KV Head：head_dim 字节 INT8 数据 + 2 字节 FP16 Scale（K 和 V 各一份）
        return 2 * num_layers * num_kv_heads * (head_dim * 1 + 2)
    return 2 * num_layers * num_kv_heads * head_dim * dtype_itemsize
