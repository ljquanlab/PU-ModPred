#!/usr/bin/env python3
"""Global out-of-fold PU training and target construction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Set, Tuple

import numpy as np
import pandas as pd
import torch

from .global_oof import sample_identity_table, validate_and_save_oof
from .multihead import build_head_assignment, clone_and_train_heads, predict_heads
from .positive_masking import update_mask_rp_diagnostics
from .rp_selection import select_reliable_positives
from .target_construction import construct_targets

STRATEGY = "Unified-PU"


def _shutdown_loader(loader) -> None:
    """Close worker iterators after each loader use."""
    if loader is None:
        return
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        try:
            iterator._shutdown_workers()
        finally:
            loader._iterator = None


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _feature_cache(
    directory: Path,
    name: str,
    prediction: Dict[str, Any],
    heldout_fold: int,
    feature_dim: int,
) -> torch.Tensor:
    features = prediction.get("features")
    if not isinstance(features, torch.Tensor):
        raise RuntimeError("feature-aware prediction did not return a Tensor")
    if features.ndim != 2 or features.shape[1] != int(feature_dim):
        raise RuntimeError(f"invalid frozen feature shape: {tuple(features.shape)}")
    record_ids = list(map(str, prediction["record_id"]))
    membership = hashlib.sha256(
        "".join(f"{record_id}\n" for record_id in record_ids).encode("utf-8")
    ).hexdigest()
    torch.save(
        {"features": features, "record_ids": record_ids},
        directory / f"{name}_features.pt",
    )
    _json(directory / f"{name}_features.metadata.json", {
        "heldout_fold": int(heldout_fold),
        "record_ids_sha256": membership,
        "feature_dimension": int(feature_dim),
        "backbone_frozen_for_head_training": True,
    })
    return features


def run_global_pu_stage1_crossfit(
    trainval_ds,
    test_ds,
    rnafm_model,
    batch_converter,
    args,
    device,
    run_dir: Path,
    *,
    chromosome_folds: Mapping[int, Set[str]],
    test_chromosomes: Set[str],
    validate_chromosome_folds: Callable[[], Dict[str, int]],
    dataset_seqnames: Callable[[Any], np.ndarray],
    seed_everything: Callable[[int], None],
    make_model: Callable[..., Any],
    print_trainable_param_summary: Callable[..., None],
    make_optimizer: Callable[..., Tuple[Any, Any, Any]],
    build_loader: Callable[..., Any],
    run_epoch: Callable[..., float],
    predict: Callable[..., Dict[str, np.ndarray]],
    pred_to_df: Callable[..., pd.DataFrame],
    save_checkpoint_without_rnafm: Callable[..., None],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run one fixed backbone and three frozen-feature heads per held-out fold."""
    del pred_to_df
    run_dir = Path(run_dir)
    stage1_root = run_dir / "global_stage1"
    stage1_root.mkdir(parents=True, exist_ok=True)

    chrom_to_fold = validate_chromosome_folds()
    seqnames = dataset_seqnames(trainval_ds)
    observed_chromosomes = set(map(str, seqnames))
    if observed_chromosomes & set(test_chromosomes):
        raise ValueError("Train+Val contains sealed Test chromosome chr8/chr9")
    fold_by_index = np.asarray([chrom_to_fold[str(value)] for value in seqnames], dtype=int)
    all_idx = np.arange(len(trainval_ds), dtype=int)
    identity = sample_identity_table(trainval_ds)
    heldout_fold_ids = sorted(chromosome_folds)
    if sorted(set(fold_by_index.tolist())) != heldout_fold_ids:
        raise ValueError("formal global OOF requires all five chromosome folds")

    fold_tables = []
    summaries = []
    for heldout_fold in heldout_fold_ids:
        heldout_idx = all_idx[fold_by_index == int(heldout_fold)]
        training_idx = all_idx[fold_by_index != int(heldout_fold)]
        if not len(training_idx) or not len(heldout_idx):
            raise ValueError(f"empty global OOF split for fold {heldout_fold}")
        if set(training_idx.tolist()) & set(heldout_idx.tolist()):
            raise AssertionError("held-out fold entered Stage1 training")

        fold_dir = stage1_root / f"holdout_fold{heldout_fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        stage1_seed = int(args.seed) + 1000 + int(heldout_fold)
        seed_everything(stage1_seed)
        model = make_model(
            trainval_ds,
            test_ds,
            rnafm_model,
            batch_converter,
            args,
            device,
        )
        if int(model.feature_dim) != 1536:
            raise RuntimeError(f"Unified PU requires 1536-D features, got {model.feature_dim}")
        print_trainable_param_summary(model, heldout_fold, "unified_global_stage1")
        optimizer, _, _ = make_optimizer(model, args)
        train_loader = build_loader(
            trainval_ds,
            training_idx,
            args.batch_size,
            True,
            args.num_workers,
            stage1_seed,
        )
        history = []
        try:
            for epoch in range(1, int(args.pu_stage1_epochs) + 1):
                loss = run_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    train=True,
                    max_grad_norm=args.max_grad_norm,
                    desc=f"{args.target_mod} Unified Stage1 holdout{heldout_fold} epoch{epoch}",
                    progress=bool(args.progress),
                    max_batches=args.debug_max_train_batches,
                )
                history.append({"epoch": epoch, "train_loss": loss})
        finally:
            _shutdown_loader(train_loader)
            del train_loader
        pd.DataFrame(history).to_csv(
            fold_dir / "stage1_training_history.tsv", sep="\t", index=False
        )

        checkpoint = fold_dir / "stage1_checkpoint.pt"
        save_checkpoint_without_rnafm(model, checkpoint, {
            "args": vars(args),
            "heldout_fold": int(heldout_fold),
            "stage1_epochs": int(args.pu_stage1_epochs),
            "strategy": STRATEGY,
        })
        training_loader = build_loader(
            trainval_ds, training_idx, args.batch_size, False, args.num_workers, stage1_seed
        )
        heldout_loader = build_loader(
            trainval_ds, heldout_idx, args.batch_size, False, args.num_workers, stage1_seed
        )
        try:
            training_pred = predict(
                model,
                training_loader,
                device,
                desc=f"{args.target_mod} Unified head-train features fold{heldout_fold}",
                progress=bool(args.progress),
                max_batches=0,
                return_features=True,
            )
        finally:
            _shutdown_loader(training_loader)
            del training_loader
        try:
            heldout_pred = predict(
                model,
                heldout_loader,
                device,
                desc=f"{args.target_mod} Unified heldout features fold{heldout_fold}",
                progress=bool(args.progress),
                max_batches=0,
                return_features=True,
            )
        finally:
            _shutdown_loader(heldout_loader)
            del heldout_loader
        predicted_idx = heldout_pred["dataset_index"].astype(int)
        if set(predicted_idx.tolist()) != set(heldout_idx.tolist()):
            raise AssertionError("held-out OOF coverage mismatch")

        training_features = _feature_cache(
            fold_dir, "train", training_pred, heldout_fold, model.feature_dim
        )
        heldout_features = _feature_cache(
            fold_dir, "heldout", heldout_pred, heldout_fold, model.feature_dim
        )
        for parameter in model.parameters():
            parameter.requires_grad = False
        training_order = training_pred["dataset_index"].astype(int)
        assignment_input = (
            identity.set_index("dataset_index").loc[training_order].reset_index()
        )
        assignment = build_head_assignment(
            assignment_input,
            heldout_fold=heldout_fold,
            assignment_seed=int(args.seed),
            heldout_indices=heldout_idx,
        )
        assignment.to_csv(fold_dir / "head_assignment.tsv", sep="\t", index=False)
        labels = torch.as_tensor(training_pred["label"], dtype=torch.float32)
        heads, head_summaries = clone_and_train_heads(
            model.classifier,
            training_features,
            labels,
            assignment,
            epochs=int(args.head_epochs),
            learning_rate=float(args.head_lr),
            weight_decay=float(args.weight_decay),
            seed=int(args.seed) + 2000 + int(heldout_fold) * 10,
            device=device,
            batch_size=int(args.head_batch_size),
        )
        head_scores = predict_heads(heads, heldout_features, device)
        table = pd.DataFrame({
            "dataset_index": predicted_idx,
            "record_id": heldout_pred["record_id"],
            "seqnames": heldout_pred["seqnames"],
            "observed_label": heldout_pred["label"].astype(int),
            "stage1_heldout_fold": int(heldout_fold),
            "base_oof_g": heldout_pred["prob"],
            **{f"head{i}_oof_g": head_scores[:, i] for i in range(3)},
        })
        if "true_label" in trainval_ds.df:
            table["true_label"] = trainval_ds.df.true_label.to_numpy(int)[predicted_idx]
            table["is_hidden_positive"] = trainval_ds.df.is_hidden_positive.to_numpy(int)[predicted_idx]
        table.to_csv(fold_dir / "multihead_heldout_predictions.tsv", sep="\t", index=False)
        _json(fold_dir / "head_training_summaries.json", head_summaries)
        fold_tables.append(table)
        summaries.append({
            "heldout_fold": int(heldout_fold),
            "train_count": int(len(training_idx)),
            "heldout_count": int(len(heldout_idx)),
            "full_stage1_model_count": 1,
            "lightweight_head_count": 3,
            "feature_dim": int(model.feature_dim),
            "heldout_labels_used_for_training": False,
        })
        if int(args.save_stage1_checkpoints) != 1:
            checkpoint.unlink(missing_ok=True)
        del heads, model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _json(stage1_root / "stage1_summaries.json", summaries)
    oof = validate_and_save_oof(fold_tables, identity, run_dir)

    ranked, candidates, selected, _, rp_metadata = select_reliable_positives(
        oof,
        run_dir / "rp_selection",
        candidate_rate=0.02,
    )
    ranked["is_rp_candidate"] = ranked.index.isin(candidates.index).astype(int)
    ranked["is_rp"] = ranked.index.isin(selected.index).astype(int)
    ranked.to_csv(run_dir / "global_multihead_oof_samples.tsv", sep="\t", index=False)
    result = construct_targets(
        ranked,
        selected.dataset_index,
        output_dir=run_dir / "targets",
    )
    update_mask_rp_diagnostics(run_dir, trainval_ds, selected.dataset_index)

    soft_targets = trainval_ds.df.label.astype(float).to_numpy(dtype=np.float32)
    result_indices = result.table.dataset_index.to_numpy(dtype=int)
    soft_targets[result_indices] = result.targets
    heldout_by_index = np.full(len(trainval_ds), -1, dtype=int)
    base_oof = np.full(len(trainval_ds), np.nan, dtype=float)
    heldout_by_index[result_indices] = result.table.stage1_heldout_fold.to_numpy(int)
    base_oof[result_indices] = result.table.base_oof_g.to_numpy(float)

    result.table.to_csv(stage1_root / "global_pu_oof_samples.tsv", sep="\t", index=False)
    metadata = {
        **result.metadata,
        "training_mode": "Unified-PU global chromosome 5-fold OOF",
        "global_c_source": "head_mean_g",
        "ordinary_u_score_source": "head_mean_g",
        "rp_candidate_rule": "per-chromosome max(1, ceil(0.02*n_U))",
        "rp_stability_rule": "head rank-percentile SD <= candidate median",
        "full_stage1_models_per_heldout_fold": 1,
        "lightweight_heads_per_heldout_fold": 3,
        "rp": rp_metadata,
    }
    _json(stage1_root / "global_pu_metadata.json", metadata)
    print(
        f"[UNIFIED_PU] c_source=head_mean_g c={metadata['c_clipped']:.8f} "
        f"ordinary_U_source=head_mean_g RP={len(selected)}",
        flush=True,
    )
    return base_oof, heldout_by_index, soft_targets, metadata
