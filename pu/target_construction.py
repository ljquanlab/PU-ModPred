"""Fixed soft target construction with reliable-positive override."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_SCALE = 0.25
CANONICAL_RP_TARGET = 0.5


@dataclass(frozen=True)
class TargetResult:
    table: pd.DataFrame
    targets: np.ndarray
    metadata: dict


def construct_targets(
    samples: pd.DataFrame,
    rp_dataset_indices,
    *,
    output_dir: Path | None = None,
) -> TargetResult:
    eps, weight_min, weight_max = 1e-6, 0.0, 1.0
    base_target_scale, rp_target = CANONICAL_SCALE, CANONICAL_RP_TARGET
    score_col = "head_mean_g"
    labels = samples.observed_label.to_numpy(dtype=int)
    if not np.isin(labels, [0, 1]).all() or not (labels == 1).any():
        raise ValueError("binary observed labels with at least one P are required")
    scores = samples[score_col].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"{score_col} contains NaN or Inf")
    positive, unlabeled = labels == 1, labels == 0
    c_raw = float(scores[positive].mean())
    c = float(np.clip(c_raw, eps, 1 - eps))
    g = np.clip(scores, eps, 1 - eps)
    raw_w = np.full(len(samples), np.nan)
    raw_w[unlabeled] = ((1 - c) / c) * (g[unlabeled] / (1 - g[unlabeled]))
    clipped_w = np.full(len(samples), np.nan)
    clipped_w[unlabeled] = np.clip(raw_w[unlabeled], weight_min, weight_max)
    base = np.ones(len(samples), dtype=np.float64)
    base[unlabeled] = base_target_scale * clipped_w[unlabeled]
    rp_ids = {int(value) for value in rp_dataset_indices}
    is_rp = samples.dataset_index.astype(int).isin(rp_ids).to_numpy()
    if np.any(is_rp & positive):
        raise ValueError("only observed U may become RP")
    final = base.copy()
    final[is_rp] = rp_target
    final[positive] = 1.0
    if not np.isfinite(final).all():
        raise RuntimeError("final targets contain NaN or Inf")
    out = samples.copy()
    out["c_source"] = score_col
    out["c_raw"] = c_raw
    out["c_clipped"] = c
    out["raw_w"] = raw_w
    out["clipped_w"] = clipped_w
    out["base_u_target"] = base
    out["is_rp"] = is_rp.astype(int)
    out["rp_target"] = np.where(is_rp, rp_target, np.nan)
    out["final_target"] = final.astype(np.float32)
    out["target_source"] = np.where(
        positive, "observed_P", np.where(is_rp, "RP_override", score_col)
    )
    metadata = {
        "variant": "Unified-PU",
        "c_source": score_col,
        "ordinary_U_target_source": score_col,
        "RP_source": "lightweight_head_ensemble",
        "c_raw": c_raw,
        "c_clipped": c,
        "base_target_scale": float(base_target_scale),
        "RP_target": float(rp_target),
        "P_target": 1.0,
        "operation_order": "raw weight -> clip -> U scale 0.25; RP override 0.5; P=1",
        "rp_count": int(is_rp.sum()),
    }
    if output_dir is not None:
        from .runtime import write_json
        output_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_dir / "final_target_table.tsv", sep="\t", index=False)
        write_json(output_dir / "global_c_metadata.json", metadata)
    return TargetResult(out, final.astype(np.float32), metadata)

