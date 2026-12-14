"""Per-chromosome reliable-positive selection."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


HEAD_SCORE_COLUMNS = [f"head{i}_oof_g" for i in range(3)]
HEAD_RANK_COLUMNS = [f"head{i}_rank_percentile" for i in range(3)]


def _stable_rank_percentile(group: pd.DataFrame, score_col: str) -> pd.Series:
    # Highest score gets percentile 1; record-ID ascending wins score ties.
    ordered = group.sort_values(
        [score_col, "record_id"], ascending=[True, False], kind="mergesort"
    )
    values = pd.Series(
        np.arange(1, len(ordered) + 1, dtype=float) / len(ordered),
        index=ordered.index,
    )
    return values.reindex(group.index)


def add_rank_features(samples: pd.DataFrame) -> pd.DataFrame:
    required = {"observed_label", "seqnames", "record_id", *HEAD_SCORE_COLUMNS}
    missing = required - set(samples.columns)
    if missing:
        raise ValueError(f"OOF table missing columns: {sorted(missing)}")
    result = samples.copy()
    for col in HEAD_RANK_COLUMNS:
        result[col] = np.nan
    unlabeled = result.observed_label.eq(0)
    for _, group in result.loc[unlabeled].groupby("seqnames", sort=True):
        for score_col, rank_col in zip(HEAD_SCORE_COLUMNS, HEAD_RANK_COLUMNS):
            result.loc[group.index, rank_col] = _stable_rank_percentile(
                group, score_col
            )
    result["head_rank_sd"] = np.nan
    result["head_rank_mean"] = np.nan
    u_ranks = result.loc[unlabeled, HEAD_RANK_COLUMNS].to_numpy(float)
    result.loc[unlabeled, "head_rank_sd"] = u_ranks.std(axis=1, ddof=0)
    result.loc[unlabeled, "head_rank_mean"] = u_ranks.mean(axis=1)
    return result


def select_reliable_positives(
    samples: pd.DataFrame,
    output_dir: Path | None = None,
    *,
    candidate_rate: float = 0.02,
    rp_target: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    if not 0 < candidate_rate <= 1:
        raise ValueError("candidate_rate must lie in (0,1]")
    ranked = add_rank_features(samples)
    candidate_indices, selected_indices, summaries = [], [], []
    for chrom, group in ranked.loc[ranked.observed_label.eq(0)].groupby(
        "seqnames", sort=True
    ):
        order = group.sort_values(
            ["head_mean_g", "record_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        n_candidates = max(1, int(math.ceil(candidate_rate * len(group))))
        candidates = order.iloc[:n_candidates]
        cutoff = float(np.median(candidates.head_rank_sd.to_numpy(float)))
        selected = candidates.loc[candidates.head_rank_sd <= cutoff]
        candidate_indices.extend(candidates.index.tolist())
        selected_indices.extend(selected.index.tolist())
        summaries.append({
            "seqnames": chrom,
            "u_count": int(len(group)),
            "candidate_count": int(len(candidates)),
            "selected_rp_count": int(len(selected)),
            "candidate_rate": float(len(candidates) / len(group)),
            "effective_rp_rate": float(len(selected) / len(group)),
            "candidate_head_mean_mean": float(candidates.head_mean_g.mean()),
            "candidate_head_mean_median": float(candidates.head_mean_g.median()),
            "candidate_rank_sd_min": float(candidates.head_rank_sd.min()),
            "candidate_rank_sd_median": cutoff,
            "candidate_rank_sd_max": float(candidates.head_rank_sd.max()),
        })
    candidates = ranked.loc[candidate_indices].copy()
    selected = ranked.loc[selected_indices].copy()
    candidates["candidate_rank_sd_cutoff"] = candidates.seqnames.map(
        pd.DataFrame(summaries).set_index("seqnames")["candidate_rank_sd_median"]
    ) if summaries else np.nan
    candidates["is_rp"] = candidates.index.isin(selected_indices).astype(int)
    selected["is_rp"] = 1
    selected["rp_target"] = float(rp_target)
    by_chrom = pd.DataFrame(summaries)
    metadata = {
        "rule": "per-chromosome head-mean top 2% U; retain rank-SD <= candidate median",
        "score_order": "head_mean_g descending",
        "tie_rule": "record_id ascending",
        "candidate_count_rule": "max(1, ceil(0.02*n_U_chromosome))",
        "rank_sd_ddof": 0,
        "candidate_rate_requested": float(candidate_rate),
        "candidate_count": int(len(candidates)),
        "selected_rp_count": int(len(selected)),
        "u_count": int(ranked.observed_label.eq(0).sum()),
        "target_value": float(rp_target),
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        candidates.to_csv(output_dir / "rp_candidates.tsv", sep="\t", index=False)
        selected.to_csv(output_dir / "rp_selected.tsv", sep="\t", index=False)
        by_chrom.to_csv(
            output_dir / "rp_selection_by_chromosome.tsv", sep="\t", index=False
        )
        (output_dir / "rp_selection_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
    return ranked, candidates, selected, by_chrom, metadata

