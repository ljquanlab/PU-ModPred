#!/usr/bin/env python3
"""Canonical deterministic positive masking shared by migrated entry points."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from .global_oof import fold_ids_for_seqnames

ALLOWED_POSITIVE_MASK_RATES = (0.1, 0.2, 0.3, 0.4, 0.5)


def parse_positive_mask_rate(value, *, allow_zero: bool = False) -> float:
    """Normalize 0.1–0.5 and their 10–50 percent aliases."""
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "positive mask rate must be one of 0.1, 0.2, 0.3, 0.4, 0.5, 10, 20, 30, 40, 50"
        ) from exc
    if parsed in (10.0, 20.0, 30.0, 40.0, 50.0):
        parsed /= 100.0
    if allow_zero and abs(parsed) < 1e-12:
        return 0.0
    for allowed in ALLOWED_POSITIVE_MASK_RATES:
        if abs(parsed - allowed) < 1e-12:
            return allowed
    raise argparse.ArgumentTypeError(
        "positive mask rate must be one of 0.1, 0.2, 0.3, 0.4, 0.5, 10, 20, 30, 40, 50"
    )


def _stable_positive_key(seed: int, seqname: str, record_id: str) -> str:
    payload = f"{int(seed)}|{str(seqname)}|{str(record_id)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _round_half_up_nonnegative(value: float) -> int:
    return int(np.floor(float(value) + 0.5))


def build_positive_mask_plan(dataset, positive_mask_rate, positive_mask_seed):
    """Build the chromosome-stratified nested mask without mutating a dataset."""
    rate = parse_positive_mask_rate(positive_mask_rate, allow_zero=True)
    seed = int(positive_mask_seed)
    df = dataset.df
    missing = {"label", "seqnames"} - set(df.columns)
    if missing:
        raise ValueError(f"mask input is missing columns: {sorted(missing)}")
    true_labels = (
        df["true_label"].astype(int).to_numpy(copy=True)
        if "true_label" in df.columns
        else df["label"].astype(int).to_numpy(copy=True)
    )
    if not np.isin(true_labels, [0, 1]).all() or not np.any(true_labels == 1):
        raise ValueError("positive masking requires binary labels and at least one P")
    dataset_indices = np.arange(len(df), dtype=int)
    seqnames = df["seqnames"].astype(str).to_numpy()
    heldout_folds = fold_ids_for_seqnames(seqnames)
    record_ids = np.asarray(
        [str(dataset._record_id(row)) for _, row in df.iterrows()], dtype=object
    )
    hidden = np.zeros(len(df), dtype=bool)
    stable_rank = np.zeros(len(df), dtype=int)
    stable_key = np.full(len(df), "", dtype=object)
    per_chromosome: Dict[str, Dict[str, Any]] = {}
    for seqname in sorted(set(seqnames.tolist())):
        chromosome = seqnames == seqname
        positive_indices = dataset_indices[chromosome & (true_labels == 1)]
        keys = {
            int(idx): _stable_positive_key(seed, seqname, record_ids[idx])
            for idx in positive_indices
        }
        ordered = sorted(
            positive_indices.tolist(),
            key=lambda idx: (keys[int(idx)], record_ids[idx], int(idx)),
        )
        for rank, idx in enumerate(ordered, start=1):
            stable_rank[int(idx)] = rank
            stable_key[int(idx)] = keys[int(idx)]
        n_hide = _round_half_up_nonnegative(rate * len(ordered))
        if n_hide:
            hidden[np.asarray(ordered[:n_hide], dtype=int)] = True
        original_u = int((chromosome & (true_labels == 0)).sum())
        per_chromosome[seqname] = {
            "n_total": int(chromosome.sum()),
            "n_original_positive": int(len(ordered)),
            "n_hidden_positive": int(n_hide),
            "n_observed_positive": int(len(ordered) - n_hide),
            "n_original_u": original_u,
            "n_observed_u": int(original_u + n_hide),
        }
    observed_labels = true_labels.copy()
    observed_labels[hidden] = 0
    membership = pd.DataFrame({
        "record_id": record_ids,
        "dataset_index": dataset_indices,
        "seqnames": seqnames,
        "heldout_fold_id": heldout_folds,
        "true_label": true_labels,
        "observed_label": observed_labels,
        "is_hidden_positive": hidden.astype(int),
        "positive_mask_rate": rate,
        "positive_mask_seed": seed,
        "stable_mask_rank": stable_rank,
        "stable_mask_key_sha256": stable_key,
    })
    canonical = membership.to_csv(sep="\t", index=False, lineterminator="\n")
    membership_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    n_original_positive = int(np.sum(true_labels == 1))
    return membership, {
        "requested_mask_rate": rate,
        "realized_mask_rate": float(hidden.sum() / n_original_positive),
        "mask_seed": seed,
        "membership_sha256": membership_sha256,
        "n_total_non_test": int(len(df)),
        "n_original_positive": n_original_positive,
        "n_original_u": int(np.sum(true_labels == 0)),
        "n_hidden_positive": int(hidden.sum()),
        "n_observed_positive": int(np.sum(observed_labels == 1)),
        "n_observed_u": int(np.sum(observed_labels == 0)),
        "actual_positive_mask_rate": float(hidden.sum() / n_original_positive),
        "n_observed_unlabeled": int(np.sum(observed_labels == 0)),
        "observed_p_to_u_ratio": float(
            np.sum(observed_labels == 1) / max(1, np.sum(observed_labels == 0))
        ),
        "expected_c": float(1.0 - rate),
        "per_chromosome_counts": per_chromosome,
    }


def apply_chromosome_stratified_positive_mask(
    trainval_ds,
    positive_mask_rate: float,
    positive_mask_seed: int,
    target_mod: str,
    run_dir: Path,
) -> Dict[str, Any]:
    """Apply observed labels before Stage1 and persist the complete audit."""
    membership, counts = build_positive_mask_plan(
        trainval_ds, positive_mask_rate, positive_mask_seed
    )
    df = trainval_ds.df
    df["true_label"] = membership.true_label.to_numpy(dtype=int)
    df["observed_label"] = membership.observed_label.to_numpy(dtype=int)
    df["is_hidden_positive"] = membership.is_hidden_positive.to_numpy(dtype=int)
    df["positive_mask_rate"] = float(counts["requested_mask_rate"])
    df["positive_mask_seed"] = int(positive_mask_seed)
    df["label"] = df["observed_label"].astype(int)
    hidden = df.is_hidden_positive.eq(1)
    if not df.loc[hidden, "true_label"].eq(1).all():
        raise AssertionError("only original P may be hidden")
    if not df.loc[hidden, "observed_label"].eq(0).all():
        raise AssertionError("hidden P must be observed U before Stage1")
    metadata = {
        "modification": str(target_mod),
        "variant": "Unified-PU",
        **counts,
        "nested_mask_rule": (
            "per chromosome stable SHA256(seed|seqname|record_id) order; "
            "Mask10 prefix subset Mask20 prefix subset Mask30 "
            "prefix subset Mask40 prefix subset Mask50"
        ),
        "integer_rule": "floor(rate * n_original_positive_chromosome + 0.5)",
        "test_excluded_from_mask": True,
    }
    mask_dir = Path(run_dir) / "mask"
    mask_dir.mkdir(parents=True, exist_ok=True)
    membership.to_csv(mask_dir / "positive_mask_membership.tsv", sep="\t", index=False)
    (mask_dir / "positive_mask_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[POSITIVE_MASK] target_mod={target_mod} "
        f"rate={counts['requested_mask_rate']:.6f} seed={positive_mask_seed} "
        f"original_P={counts['n_original_positive']} "
        f"hidden_P={counts['n_hidden_positive']} "
        f"membership_sha256={counts['membership_sha256']}",
        flush=True,
    )
    return metadata


def update_mask_rp_diagnostics(run_dir, trainval_ds, selected_indices):
    """Append hidden-P RP recovery counts after canonical RP selection."""
    path = Path(run_dir) / "mask" / "positive_mask_metadata.json"
    if not path.is_file() or "is_hidden_positive" not in trainval_ds.df.columns:
        return None
    selected = {int(value) for value in selected_indices}
    hidden = set(np.flatnonzero(trainval_ds.df.is_hidden_positive.to_numpy(int)))
    recovered = hidden & selected
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata.update({
        "n_hidden_positive_selected_as_rp": int(len(recovered)),
        "hidden_positive_rp_rate": float(len(recovered) / len(hidden)) if hidden else 0.0,
        "n_hidden_positive_with_ordinary_u_target": int(len(hidden - recovered)),
    })
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def prediction_evaluation_labels(dataset, prediction):
    """Return true labels for masked evaluation while auditing observed labels."""
    indices = np.asarray(prediction["dataset_index"], dtype=int)
    observed = dataset.df["observed_label"].to_numpy(dtype=int)[indices]
    if not np.array_equal(observed, np.asarray(prediction["label"], dtype=int)):
        raise AssertionError("prediction training label is not the observed label")
    return (
        dataset.df["true_label"].to_numpy(dtype=int)[indices],
        observed,
        dataset.df["is_hidden_positive"].to_numpy(dtype=int)[indices],
    )
