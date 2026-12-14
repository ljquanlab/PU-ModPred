"""Global Train+Val chromosome five-fold multihead OOF integrity helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CHROMOSOME_FOLDS = {
    1: {"chr1", "chr11", "chr13", "chr21", "chrY"},
    2: {"chr10", "chr14", "chr16", "chr22", "chrX"},
    3: {"chr2", "chr12", "chr15", "chr20"},
    4: {"chr3", "chr5", "chr18", "chr19"},
    5: {"chr4", "chr6", "chr7", "chr17"},
}
TEST_CHROMOSOMES = {"chr8", "chr9"}


def fold_ids_for_seqnames(seqnames) -> np.ndarray:
    mapping = {
        chrom: fold for fold, chromosomes in CHROMOSOME_FOLDS.items()
        for chrom in chromosomes
    }
    values = np.asarray(seqnames, dtype=str)
    observed = set(values)
    if observed & TEST_CHROMOSOMES:
        raise ValueError("Train+Val contains sealed Test chromosome chr8/chr9")
    unknown = observed - set(mapping)
    if unknown:
        raise ValueError(f"Unknown Train+Val chromosomes: {sorted(unknown)}")
    return np.asarray([mapping[value] for value in values], dtype=int)


def fold_split(seqnames, heldout_fold: int):
    fold_ids = fold_ids_for_seqnames(seqnames)
    all_indices = np.arange(len(fold_ids), dtype=int)
    heldout = all_indices[fold_ids == int(heldout_fold)]
    training = all_indices[fold_ids != int(heldout_fold)]
    if not len(training) or not len(heldout) or set(training) & set(heldout):
        raise ValueError("invalid global OOF fold split")
    return training, heldout


def sample_identity_table(dataset) -> pd.DataFrame:
    labels = dataset.df[
        "observed_label" if "observed_label" in dataset.df else "label"
    ].astype(int)
    table = pd.DataFrame({
        "dataset_index": np.arange(len(dataset), dtype=int),
        "record_id": [dataset._record_id(row) for _, row in dataset.df.iterrows()],
        "seqnames": dataset.df["seqnames"].astype(str).to_numpy(),
        "observed_label": labels.to_numpy(),
    })
    if "true_label" in dataset.df:
        table["true_label"] = dataset.df["true_label"].astype(int).to_numpy()
    return table


def validate_and_save_oof(
    fold_tables: list[pd.DataFrame],
    expected: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    required = {
        "dataset_index", "record_id", "seqnames", "observed_label",
        "stage1_heldout_fold", "base_oof_g", "head0_oof_g",
        "head1_oof_g", "head2_oof_g",
    }
    table = pd.concat(fold_tables, ignore_index=True)
    missing = required - set(table)
    if missing:
        raise ValueError(f"multihead OOF fields missing: {sorted(missing)}")
    if table.dataset_index.duplicated().any():
        raise ValueError("each dataset index must have exactly one OOF row")
    aligned = table.sort_values("dataset_index").reset_index(drop=True)
    exp = expected.sort_values("dataset_index").reset_index(drop=True)
    if not np.array_equal(aligned.dataset_index, exp.dataset_index):
        raise ValueError("OOF dataset-index coverage is not exact")
    if not np.array_equal(aligned.record_id.astype(str), exp.record_id.astype(str)):
        raise ValueError("OOF record-ID coverage is not exact")
    score_cols = ["base_oof_g", "head0_oof_g", "head1_oof_g", "head2_oof_g"]
    if not np.isfinite(aligned[score_cols].to_numpy(float)).all():
        raise ValueError("OOF scores contain NaN or Inf")
    scores = aligned[[f"head{i}_oof_g" for i in range(3)]].to_numpy(float)
    aligned["head_mean_g"] = scores.mean(axis=1)
    aligned["head_median_g"] = np.median(scores, axis=1)
    aligned["head_score_sd"] = scores.std(axis=1, ddof=0)
    aligned["head_score_min"] = scores.min(axis=1)
    aligned["head_score_max"] = scores.max(axis=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(
        output_dir / "global_multihead_oof_samples.tsv", sep="\t", index=False
    )
    metadata = {
        "protocol": "global Train+Val five-fold OOF PU",
        "n_samples": int(len(aligned)),
        "base_oof_count_per_sample": 1,
        "head_oof_count_per_sample": [1, 1, 1],
        "record_id_coverage_exact": True,
        "scores_finite": True,
        "full_stage1_models_per_global_oof": 5,
        "lightweight_heads_per_heldout_fold": 3,
    }
    (output_dir / "global_multihead_oof_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return aligned


def assert_training_excludes_heldout(
    training_indices, heldout_indices, predicted_indices
) -> None:
    training, heldout, predicted = map(
        lambda x: {int(v) for v in x},
        (training_indices, heldout_indices, predicted_indices),
    )
    if training & heldout or predicted != heldout:
        raise AssertionError("held-out OOF leakage or coverage violation")


