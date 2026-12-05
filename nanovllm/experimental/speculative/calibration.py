from __future__ import annotations

import math


def _auroc_from_pairs(probs: list[float], labels: list[int]) -> float:
    """精确计算二分类 AUROC（含平局 0.5 修正），无额外第三方依赖。"""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = sorted(range(len(probs)), key=lambda idx: probs[idx])
    rank_sum_pos = 0.0
    i = 0
    n = len(order)
    while i < n:
        j = i
        while j + 1 < n and probs[order[j + 1]] == probs[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-based average rank for ties
        for k in range(i, j + 1):
            if labels[order[k]] == 1:
                rank_sum_pos += avg_rank
        i = j + 1

    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_confidence_calibration(
    records: list[tuple[list[float], int]],
    num_bins: int = 20,
) -> dict:
    """
    与 DeepSpec `PerPositionConfidenceMetrics` 口径一致的置信度校准评估：
    - 每条记录为 (per_pos_confidences, num_accepted)；
    - 预测概率取累积存活概率 cumprod_pred[j] = Π_{i=0..j} c_i；
    - 真实标签取前缀接受指示 prefix_label[j] = 1 if j < num_accepted else 0；
    - 按位置及总体加权汇报 ECE、AUROC、Brier Score 与平均预测/真实接受率。
    """
    if not records:
        return {
            "num_proposals": 0,
            "ece_mean": float("nan"),
            "auc_mean": float("nan"),
            "brier_mean": float("nan"),
            "pred_mean": float("nan"),
            "target_mean": float("nan"),
            "per_position": [],
        }

    max_pos = max(len(confs) for confs, _ in records)
    pos_probs: list[list[float]] = [[] for _ in range(max_pos)]
    pos_labels: list[list[int]] = [[] for _ in range(max_pos)]

    for confs, accepted in records:
        surv = 1.0
        for j, c in enumerate(confs):
            c_clamped = max(1e-8, min(1.0 - 1e-8, float(c)))
            surv *= c_clamped
            pos_probs[j].append(surv)
            pos_labels[j].append(1 if j < accepted else 0)

    per_position: list[dict] = []
    total_w = 0.0
    w_ece = 0.0
    w_brier = 0.0
    w_pred = 0.0
    w_target = 0.0
    auc_w = 0.0
    w_auc = 0.0

    for j in range(max_pos):
        ps = pos_probs[j]
        ys = pos_labels[j]
        count = len(ps)
        if count == 0:
            continue

        bin_counts = [0] * num_bins
        bin_pred = [0.0] * num_bins
        bin_target = [0.0] * num_bins
        brier_sum = 0.0
        for p, y in zip(ps, ys):
            b = min(num_bins - 1, int(p * num_bins))
            bin_counts[b] += 1
            bin_pred[b] += p
            bin_target[b] += y
            brier_sum += (p - y) ** 2

        ece = sum(abs(bin_pred[b] - bin_target[b]) for b in range(num_bins)) / count
        brier = brier_sum / count
        auc = _auroc_from_pairs(ps, ys)
        pred_mean = sum(ps) / count
        target_mean = sum(ys) / count

        per_position.append(
            {
                "position": j,
                "count": count,
                "ece": round(ece, 4),
                "auc": round(auc, 4) if not math.isnan(auc) else None,
                "brier": round(brier, 4),
                "pred_mean": round(pred_mean, 4),
                "target_mean": round(target_mean, 4),
            }
        )

        total_w += count
        w_ece += ece * count
        w_brier += brier * count
        w_pred += pred_mean * count
        w_target += target_mean * count
        if not math.isnan(auc):
            auc_w += count
            w_auc += auc * count

    return {
        "num_proposals": len(records),
        "ece_mean": round(w_ece / total_w, 4) if total_w > 0 else None,
        "auc_mean": round(w_auc / auc_w, 4) if auc_w > 0 else None,
        "brier_mean": round(w_brier / total_w, 4) if total_w > 0 else None,
        "pred_mean": round(w_pred / total_w, 4) if total_w > 0 else None,
        "target_mean": round(w_target / total_w, 4) if total_w > 0 else None,
        "per_position": per_position,
    }
