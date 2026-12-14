#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hidden-positive recovery evaluation for Global OOF PU outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Union

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


SCORE_COLUMNS = ("head_mean_g", "final_target")


def parse_recovery_thresholds(raw: Union[str, Iterable[float]]) -> List[float]:
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        values = [float(part) for part in parts]
    else:
        values = [float(value) for value in raw]
    if not values:
        raise ValueError("pu_recovery_thresholds must contain at least one value")
    if any(not np.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
        raise ValueError(f"pu_recovery_thresholds must be finite values in [0, 1], got {values}")
    return values


def _distribution_row(group_name: str, score_name: str, values: pd.Series) -> Dict[str, Any]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "group": group_name,
        "score": score_name,
        "count": int(len(numeric)),
        "mean": float(numeric.mean()) if len(numeric) else float("nan"),
        "std": float(numeric.std(ddof=1)) if len(numeric) > 1 else float("nan"),
        "median": float(numeric.median()) if len(numeric) else float("nan"),
        "q25": float(numeric.quantile(0.25)) if len(numeric) else float("nan"),
        "q75": float(numeric.quantile(0.75)) if len(numeric) else float("nan"),
        "min": float(numeric.min()) if len(numeric) else float("nan"),
        "max": float(numeric.max()) if len(numeric) else float("nan"),
    }


def _safe_recovery_metrics(labels: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    finite = np.isfinite(scores)
    labels = labels[finite].astype(int)
    scores = scores[finite].astype(float)
    if len(labels) == 0:
        return {"auroc": float("nan"), "aupr": float("nan"), "reason": "no finite observed-U scores"}
    if len(np.unique(labels)) < 2:
        return {"auroc": float("nan"), "aupr": float("nan"), "reason": "observed U contains only one recovery class"}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "aupr": float(average_precision_score(labels, scores)),
        "reason": None,
    }


def _infer_single_value(df: pd.DataFrame, column: str) -> float:
    if column not in df.columns:
        return float("nan")
    values = pd.to_numeric(df[column], errors="coerce").dropna().unique()
    return float(values[0]) if len(values) else float("nan")


def evaluate_hidden_positive_recovery(
    oof_samples: Union[pd.DataFrame, str, Path],
    output_dir: Union[str, Path],
    positive_mask_rate: float,
    pu_recovery_thresholds: Union[str, Iterable[float]] = "0.5,0.7,0.9",
    estimated_global_c_raw: float = float("nan"),
    estimated_global_c_clipped: float = float("nan"),
) -> Dict[str, Any]:
    """Evaluate hidden-P recovery among observed U and write all required artifacts."""
    df = oof_samples.copy() if isinstance(oof_samples, pd.DataFrame) else pd.read_csv(oof_samples, sep="\t")
    required = {"true_label", "observed_label", "is_hidden_positive", *SCORE_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"OOF samples missing recovery columns: {sorted(missing)}")

    thresholds = parse_recovery_thresholds(pu_recovery_thresholds)
    rate = float(positive_mask_rate)
    if not (0.0 <= rate < 1.0):
        raise ValueError(f"positive_mask_rate must satisfy 0.0 <= rate < 1.0, got {rate}")
    if not np.isfinite(estimated_global_c_raw):
        estimated_global_c_raw = _infer_single_value(df, "c_raw")
    if not np.isfinite(estimated_global_c_clipped):
        estimated_global_c_clipped = _infer_single_value(df, "c_clipped")

    observed_u = df.loc[pd.to_numeric(df["observed_label"], errors="raise").astype(int) == 0].copy()
    observed_u["recovery_label"] = pd.to_numeric(observed_u["is_hidden_positive"], errors="raise").astype(int)
    hidden_mask = observed_u["recovery_label"] == 1
    original_zero_mask = pd.to_numeric(observed_u["true_label"], errors="raise").astype(int) == 0
    groups = {
        "hidden_positive": observed_u.loc[hidden_mask],
        "original_label0": observed_u.loc[original_zero_mask],
    }

    summary_rows = []
    for group_name, group_df in groups.items():
        for score_name in SCORE_COLUMNS:
            summary_rows.append(_distribution_row(group_name, score_name, group_df[score_name]))
    summary_df = pd.DataFrame(summary_rows)

    threshold_rows = []
    for threshold in thresholds:
        for group_name, group_df in groups.items():
            values = pd.to_numeric(group_df["final_target"], errors="coerce").dropna()
            n_high = int((values >= threshold).sum())
            threshold_rows.append({
                "threshold": float(threshold),
                "group": group_name,
                "count": int(len(values)),
                "count_at_or_above": n_high,
                "fraction_at_or_above": float(n_high / len(values)) if len(values) else float("nan"),
            })
    threshold_df = pd.DataFrame(threshold_rows)

    recovery_labels = observed_u["recovery_label"].to_numpy(dtype=int)
    score_metrics = {}
    topk_rows = []
    k = int(hidden_mask.sum())
    for score_name in SCORE_COLUMNS:
        scores = pd.to_numeric(observed_u[score_name], errors="coerce").to_numpy(dtype=float)
        score_metrics[score_name] = _safe_recovery_metrics(recovery_labels, scores)
        finite_table = observed_u.loc[np.isfinite(scores)].copy()
        finite_table["_score"] = scores[np.isfinite(scores)]
        tie_columns = ["_score"]
        ascending = [False]
        if "dataset_index" in finite_table.columns:
            tie_columns.append("dataset_index")
            ascending.append(True)
        ranked = finite_table.sort_values(tie_columns, ascending=ascending, kind="mergesort")
        effective_k = min(k, len(ranked))
        if k == 0:
            topk_hidden = 0
            recall_at_k = float("nan")
            precision_at_k = float("nan")
            reason = "no hidden positives"
        else:
            topk_hidden = int(ranked.head(effective_k)["is_hidden_positive"].astype(int).sum())
            recall_at_k = float(topk_hidden / k)
            precision_at_k = float(topk_hidden / effective_k) if effective_k > 0 else float("nan")
            reason = None if effective_k > 0 else "no finite observed-U scores"
        topk_rows.append({
            "score": score_name,
            "k_hidden_positive": k,
            "effective_k": int(effective_k),
            "topk_hidden_positive_count": topk_hidden,
            "recall_at_k": recall_at_k,
            "precision_at_k": precision_at_k,
            "reason": reason,
        })
    topk_df = pd.DataFrame(topk_rows)

    expected_c = float(1.0 - rate)
    metrics = {
        "n_observed_unlabeled": int(len(observed_u)),
        "n_hidden_positive": k,
        "n_original_label0": int(original_zero_mask.sum()),
        "recovery_metrics": score_metrics,
        "positive_mask_rate": rate,
        "expected_c": expected_c,
        "estimated_global_c_raw": float(estimated_global_c_raw),
        "estimated_global_c_clipped": float(estimated_global_c_clipped),
        "absolute_error_raw": float(abs(estimated_global_c_raw - expected_c)) if np.isfinite(estimated_global_c_raw) else float("nan"),
        "absolute_error_clipped": float(abs(estimated_global_c_clipped - expected_c)) if np.isfinite(estimated_global_c_clipped) else float("nan"),
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_path / "hidden_positive_recovery_summary.tsv", sep="\t", index=False)
    threshold_df.to_csv(output_path / "hidden_positive_soft_thresholds.tsv", sep="\t", index=False)
    topk_df.to_csv(output_path / "hidden_positive_topk.tsv", sep="\t", index=False)
    (output_path / "hidden_positive_recovery_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[PU_RECOVERY] observed_U={len(observed_u)} hidden_P={k} "
        f"original_label0={int(original_zero_mask.sum())} output_dir={output_path}",
        flush=True,
    )
    return {
        "summary": summary_df,
        "thresholds": threshold_df,
        "topk": topk_df,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline hidden-positive recovery evaluation")
    parser.add_argument("--oof_samples", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--positive_mask_rate", type=float, required=True)
    parser.add_argument("--pu_recovery_thresholds", type=str, default="0.5,0.7,0.9")
    args = parser.parse_args()
    evaluate_hidden_positive_recovery(args.oof_samples, args.output_dir, args.positive_mask_rate, args.pu_recovery_thresholds)


if __name__ == "__main__":
    main()
