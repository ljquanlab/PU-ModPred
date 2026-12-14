#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared metrics for independent binary-classification test predictions."""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, matthews_corrcoef, roc_auc_score


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def _safe_aupr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")


def _validate_inputs(
    y_true: Sequence[Any],
    y_score: Sequence[float],
    sample_ids: Optional[Sequence[Any]],
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    true_array = np.asarray(y_true)
    score_array = np.asarray(y_score)
    if true_array.ndim != 1 or score_array.ndim != 1:
        raise ValueError("y_true and y_score must be one-dimensional")
    if len(true_array) == 0:
        raise ValueError("y_true and y_score must not be empty")
    if len(true_array) != len(score_array):
        raise ValueError(
            f"y_true and y_score length mismatch: {len(true_array)} vs {len(score_array)}"
        )
    if not np.isin(true_array, [0, 1]).all():
        raise ValueError("y_true must contain only binary labels 0 and 1")

    id_array = None
    if sample_ids is not None:
        id_array = np.asarray(sample_ids)
        if id_array.ndim != 1:
            raise ValueError("sample_ids must be one-dimensional")
        if len(id_array) != len(true_array):
            raise ValueError(
                f"sample_ids and y_true length mismatch: {len(id_array)} vs {len(true_array)}"
            )

    return true_array.astype(int), score_array, id_array


def _stable_descending_score_order(
    y_score: np.ndarray,
    sample_ids: Optional[np.ndarray],
) -> np.ndarray:
    original_index = np.arange(len(y_score), dtype=np.int64)
    if sample_ids is None:
        return np.lexsort((original_index, -y_score))
    sample_keys = np.asarray([str(value) for value in sample_ids], dtype=str)
    return np.lexsort((original_index, sample_keys, -y_score))


def compute_binary_classification_metrics(
    y_true: Sequence[Any],
    y_score: Sequence[float],
    threshold: float,
    sample_ids: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Compute thresholded and ranking metrics for an independent Test set."""
    y_true_array, y_score_array, sample_id_array = _validate_inputs(
        y_true,
        y_score,
        sample_ids,
    )
    threshold = float(threshold)
    y_pred = (y_score_array >= threshold).astype(int)

    tp = int(((y_true_array == 1) & (y_pred == 1)).sum())
    tn = int(((y_true_array == 0) & (y_pred == 0)).sum())
    fp = int(((y_true_array == 0) & (y_pred == 1)).sum())
    fn = int(((y_true_array == 1) & (y_pred == 0)).sum())
    acc = float(accuracy_score(y_true_array, y_pred))
    mcc = float(matthews_corrcoef(y_true_array, y_pred))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    sn = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    sp = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    recall = sn
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0 and not np.isnan(recall)
        else 0.0
    )
    if not np.isnan(recall) and not np.isclose(recall, sn, equal_nan=True):
        raise AssertionError("Recall and SN must be identical.")

    n_samples = int(len(y_true_array))
    top1_k = max(1, int(math.ceil(0.01 * n_samples)))
    top5_k = max(1, int(math.ceil(0.05 * n_samples)))
    top10_k = max(1, int(math.ceil(0.10 * n_samples)))
    ranking = _stable_descending_score_order(y_score_array, sample_id_array)
    precision_at_top1pct = float((y_true_array[ranking[:top1_k]] == 1).sum() / top1_k)
    precision_at_top5pct = float((y_true_array[ranking[:top5_k]] == 1).sum() / top5_k)
    precision_at_top10pct = float((y_true_array[ranking[:top10_k]] == 1).sum() / top10_k)

    predicted_positive_count = int((y_pred == 1).sum())
    predicted_positive_rate = float(predicted_positive_count / n_samples)
    if predicted_positive_rate == 0.0:
        warnings.warn(
            "PU-score is NaN because predicted_positive_rate is zero",
            RuntimeWarning,
            stacklevel=2,
        )
        pu_score = float("nan")
    else:
        pu_score = float(recall ** 2 / predicted_positive_rate)

    return {
        "test_auroc": _safe_auc(y_true_array, y_score_array),
        "test_aupr": _safe_aupr(y_true_array, y_score_array),
        "test_acc": acc,
        "test_mcc": mcc,
        "test_precision": float(precision),
        "test_recall": float(recall),
        "test_f1": float(f1),
        "test_sn": float(sn),
        "test_sp": float(sp),
        "threshold": threshold,
        "n": n_samples,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "test_precision_at_top1pct": precision_at_top1pct,
        "test_precision_at_top5pct": precision_at_top5pct,
        "test_precision_at_top10pct": precision_at_top10pct,
        "test_pu_score": pu_score,
        "top1_k": top1_k,
        "top5_k": top5_k,
        "top10_k": top10_k,
        "predicted_positive_count": predicted_positive_count,
        "predicted_positive_rate": predicted_positive_rate,
    }
