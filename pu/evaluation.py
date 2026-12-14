"""Deterministic classification, PU-score, and Precision@Top reporting."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)

TOP_PERCENTS = (1, 5, 10, 20, 30, 40, 50)

RANKING_RESULT_COLUMNS = [
    ("Precision@Top1%", "Precision@Top1%"),
    ("Precision@Top5%", "Precision@Top5%"),
    ("Precision@Top10%", "Precision@Top10%"),
    ("Precision@Top20%", "Precision@Top20%"),
    ("Precision@Top30%", "Precision@Top30%"),
    ("Precision@Top40%", "Precision@Top40%"),
    ("Precision@Top50%", "Precision@Top50%"),
    ("PU-score", "PU-score"),
]

CLASSIFICATION_RESULT_COLUMNS = [
    ("Recall / SN", "Recall"),
    ("Precision", "Precision"),
    ("F1", "F1"),
    ("AUROC", "AUROC"),
    ("AUPR", "AUPR"),
    ("MCC", "MCC"),
    ("ACC", "ACC"),
    ("SP", "SP"),
]


def _safe_metric(function, y, p):
    try:
        return float(function(y, p)) if len(np.unique(y)) > 1 else float("nan")
    except ValueError:
        return float("nan")


def binary_metrics(y_true, y_prob, threshold=0.5) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    pred = (p >= float(threshold)).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else 0.0
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ppr = float(pred.mean()) if len(pred) else float("nan")
    result = {
        "Recall": float(recall), "SN": float(recall),
        "Precision": float(precision), "F1": float(f1),
        "AUROC": _safe_metric(roc_auc_score, y, p),
        "AUPR": _safe_metric(average_precision_score, y, p),
        "MCC": float(matthews_corrcoef(y, pred)) if len(y) else float("nan"),
        "ACC": float(accuracy_score(y, pred)) if len(y) else float("nan"),
        "SP": float(specificity),
        "predicted_positive_rate": ppr,
        "threshold": float(threshold),
        "n": int(len(y)), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
    result["PU-score"] = float(recall**2 / ppr) if ppr > 0 else float("nan")
    return result


def precision_at_top_percent(y_true, y_prob, record_ids, percents=TOP_PERCENTS):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    ids = np.asarray([str(value) for value in record_ids])
    order = np.lexsort((np.arange(len(y)), ids, -p))
    rows, values = [], {}
    for percent in percents:
        k = max(1, int(math.ceil(float(percent) / 100 * len(y))))
        retrieved = int((y[order[:k]] == 1).sum())
        precision = retrieved / k
        values[int(percent)] = float(precision)
        rows.append({
            "top_percent": int(percent), "k_samples": k,
            "positives_retrieved": retrieved,
            "precision": precision,
        })
    return values, pd.DataFrame(rows), order


def evaluate_predictions(y_true, y_prob, record_ids, threshold=0.5):
    metrics = binary_metrics(y_true, y_prob, threshold)
    precisions, table, order = precision_at_top_percent(y_true, y_prob, record_ids)
    metrics.update({f"Precision@Top{k}%": value for k, value in precisions.items()})
    return metrics, table, order


def _format_result_table(summaries, columns, group_name):
    if not summaries:
        raise ValueError("at least one fold summary is required")
    display_rows = []
    statistics_rows = []
    for summary in summaries:
        row = {"Fold": f"Fold{int(summary['fold'])}"}
        for display_name, metric_key in columns:
            value = float(summary[metric_key])
            row[display_name] = f"{value:.6f}"
        display_rows.append(row)
    mean_std = {"Fold": "Mean ± Std"}
    for display_name, metric_key in columns:
        values = np.asarray([float(row[metric_key]) for row in summaries], dtype=float)
        mean = float(np.nanmean(values))
        std = float(np.nanstd(values, ddof=1 if len(values) > 1 else 0))
        mean_std[display_name] = f"{mean:.6f} ± {std:.6f}"
        statistics_rows.append({
            "table": group_name,
            "display_metric": display_name,
            "metric_key": metric_key,
            "n_folds": int(len(values)),
            "mean": mean,
            "std": std,
            "std_ddof": 1 if len(values) > 1 else 0,
        })
    display_rows.append(mean_std)
    return pd.DataFrame(display_rows), statistics_rows


def format_terminal_result_tables(summaries):
    """Return exactly two terminal tables plus machine-readable fold statistics."""
    ranking, ranking_stats = _format_result_table(
        summaries, RANKING_RESULT_COLUMNS, "ranking_and_pu"
    )
    classification, classification_stats = _format_result_table(
        summaries, CLASSIFICATION_RESULT_COLUMNS, "classification"
    )
    text = (
        "[TABLE 1] Precision@Top and PU-score\n"
        + ranking.to_string(index=False)
        + "\n\n[TABLE 2] Classification metrics\n"
        + classification.to_string(index=False)
    )
    return text, pd.DataFrame(ranking_stats + classification_stats)

