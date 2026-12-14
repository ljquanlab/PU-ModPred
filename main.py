#!/usr/bin/env python3
"""Fixed 201 nt RNA modification training and evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, matthews_corrcoef, roc_auc_score
from tqdm.auto import tqdm

from data_loader.dataloader import ID_TO_MOD, RNAModDataset, collate_fn
from metrics import compute_binary_classification_metrics
from model.model import Model, load_rnafm
from pu.positive_masking import apply_chromosome_stratified_positive_mask, parse_positive_mask_rate
from pu.evaluation import precision_at_top_percent
from pu.pu_evaluation import evaluate_hidden_positive_recovery, parse_recovery_thresholds
from pu.pu_strategy import run_global_pu_stage1_crossfit
from pu.runtime import choose_cpu_config, raise_nofile_soft_limit, sha256_file
from pu.stage2_loss import compute_stage2_pu_loss

CODE_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = CODE_ROOT / "data"
DEFAULT_STRUCT_ROOT = CODE_ROOT / "assets" / "RiNALMo"
DEFAULT_RNAFM_DIR = Path("/data01/tian/Multiple_modifications/pretrained/RNA-FM")
DEFAULT_RUN_ROOT = CODE_ROOT / "runs"
CHROMOSOME_FOLDS = {
    1: {"chr1", "chr11", "chr13", "chr21", "chrY"},
    2: {"chr10", "chr14", "chr16", "chr22", "chrX"},
    3: {"chr2", "chr12", "chr15", "chr20"},
    4: {"chr3", "chr5", "chr18", "chr19"},
    5: {"chr4", "chr6", "chr7", "chr17"},
}
TEST_CHROMOSOMES = {"chr8", "chr9"}

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def safe_aupr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    acc = float(accuracy_score(y_true, y_pred)) if len(y_true) else float("nan")
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(y_true) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    sn = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    sp = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    recall = sn
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0 and not pd.isna(recall)
        else 0.0
    )
    if not pd.isna(recall) and not np.isclose(recall, sn, equal_nan=True):
        raise AssertionError("Recall and SN must be identical.")
    return {
        "auroc": safe_auc(y_true, y_prob),
        "aupr": safe_aupr(y_true, y_prob),
        "acc": acc,
        "mcc": mcc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "sn": float(sn),
        "sp": float(sp),
        "gap": float(abs(sn - sp)) if not pd.isna(sn) and not pd.isna(sp) else float("nan"),
        "n": int(len(y_true)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def sweep_mcc_threshold(
    y: np.ndarray,
    p: np.ndarray,
    grid: np.ndarray,
):
    df = pd.DataFrame([{"threshold": float(t), **binary_metrics(y, p, float(t))} for t in grid])
    df["_distance_to_0p5"] = (df["threshold"] - 0.5).abs()
    best = df.sort_values(
        ["mcc", "acc", "_distance_to_0p5", "threshold"],
        ascending=[False, False, True, True],
    ).iloc[0].drop(labels=["_distance_to_0p5"]).to_dict()
    df = df.drop(columns=["_distance_to_0p5"])
    return float(best["threshold"]), best, df


def sweep_f1_threshold(y: np.ndarray, p: np.ndarray, grid: np.ndarray):
    df = pd.DataFrame([{"threshold": float(t), **binary_metrics(y, p, float(t))} for t in grid])
    df["_distance_to_0p5"] = (df["threshold"] - 0.5).abs()
    best = df.sort_values(
        ["f1", "mcc", "acc", "_distance_to_0p5", "threshold"],
        ascending=[False, False, False, True, True],
    ).iloc[0].drop(labels=["_distance_to_0p5"]).to_dict()
    df = df.drop(columns=["_distance_to_0p5"])
    return float(best["threshold"]), best, df

def choose_single_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_mod: str,
    mode: str,
    t_min: float,
    t_max: float,
    t_step: float,
):
    grid = np.round(np.arange(t_min, t_max + 1e-9, t_step), 10)

    if mode == "mcc":
        threshold, best, curve = sweep_mcc_threshold(
            y_true,
            y_prob,
            grid,
        )
    elif mode == "f1":
        threshold, best, curve = sweep_f1_threshold(
            y_true,
            y_prob,
            grid,
        )
    elif mode == "fixed":
        threshold = float(t_min)
        best = {"threshold": threshold, **binary_metrics(y_true, y_prob, threshold)}
        curve = pd.DataFrame([best])
    else:
        raise ValueError(f"Unknown threshold_mode: {mode}")

    best = {"mode": mode, **best}

    return threshold, best, curve


def evaluate_single_mod(
    pred: Dict[str, np.ndarray],
    threshold: float,
    target_mod: str,
):
    metrics = compute_binary_classification_metrics(
        pred["label"],
        pred["prob"],
        threshold,
        sample_ids=pred.get("record_id"),
    )
    top_precisions, top_table, _ = precision_at_top_percent(
        pred["label"],
        pred["prob"],
        pred.get("record_id", np.arange(len(pred["label"]))),
    )
    top_k_by_percent = {
        int(row.top_percent): int(row.k_samples)
        for row in top_table.itertuples(index=False)
    }
    for percent, value in top_precisions.items():
        metric_name = f"test_precision_at_top{int(percent)}pct"
        if metric_name in metrics and not np.isclose(
            float(metrics[metric_name]),
            float(value),
            equal_nan=True,
        ):
            raise AssertionError(f"inconsistent {metric_name} implementations")
        metrics[metric_name] = float(value)
        metrics[f"top{int(percent)}_k"] = top_k_by_percent[int(percent)]

    row = {
        "mod_name": target_mod,
        **metrics,
    }

    return pd.DataFrame([row]), row


def format_result_df(df: pd.DataFrame) -> str:
    out = df.copy()
    for c in out.columns:
        if c.startswith("test_") or c == "threshold":
            out[c] = out[c].map(lambda x: f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x))
    return out.to_csv(sep="\t", index=False)


TERMINAL_PU_CONFIGURATION_COLUMNS = [
    ("n_original_positive", ("n_original_positive",)),
    ("n_hidden_positive", ("n_hidden_positive",)),
    ("n_observed_positive", ("n_observed_positive",)),
    ("n_observed_unlabeled", ("n_observed_unlabeled",)),
    ("observed_p_to_u_ratio", ("observed_p_to_u_ratio",)),
    ("stage2_pu_balance_mode", ("stage2_pu_balance_mode",)),
    ("enable_pu_recovery_eval", ("enable_pu_recovery_eval",)),
    ("expected_c", ("expected_c",)),
    ("global_c_raw", ("global_c_raw",)),
    ("global_c_clipped", ("global_c_clipped",)),
]

TERMINAL_CLASSIFICATION_COLUMNS = [
    ("Recall / SN", ("test_sn", "test_recall")),
    ("Precision", ("test_precision",)),
    ("F1", ("test_f1",)),
    ("AUROC", ("test_auroc",)),
    ("AUPR", ("test_aupr",)),
    ("MCC", ("test_mcc",)),
    ("ACC", ("test_acc",)),
    ("SP", ("test_sp",)),
    ("predicted_positive_rate", ("predicted_positive_rate",)),
]

TERMINAL_PU_RANKING_COLUMNS = [
    ("Precision@Top1%", ("test_precision_at_top1pct",)),
    ("Precision@Top5%", ("test_precision_at_top5pct",)),
    ("Precision@Top10%", ("test_precision_at_top10pct",)),
    ("Precision@Top20%", ("test_precision_at_top20pct",)),
    ("Precision@Top30%", ("test_precision_at_top30pct",)),
    ("Precision@Top40%", ("test_precision_at_top40pct",)),
    ("Precision@Top50%", ("test_precision_at_top50pct",)),
    ("PU-score", ("test_pu_score",)),
]


def _format_terminal_value(value: Any) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6f}"
    return str(value)


def _build_terminal_table(
    df: pd.DataFrame,
    columns: List[Tuple[str, Tuple[str, ...]]],
) -> pd.DataFrame:
    table = pd.DataFrame(index=df.index)
    for output_name, source_names in columns:
        source_name = next((name for name in source_names if name in df.columns), None)
        if source_name is None:
            table[output_name] = ["NA"] * len(df)
        else:
            table[output_name] = df[source_name].map(_format_terminal_value)
    if "mod_name" in df.columns:
        table.index = df["mod_name"].astype(str)
        table.index.name = "mod_name"
    return table


def format_terminal_result_tables(df: pd.DataFrame) -> str:
    tables = [
        (
            "TABLE 1: PU configuration",
            _build_terminal_table(df, TERMINAL_PU_CONFIGURATION_COLUMNS),
        ),
        (
            "TABLE 2: Classification metrics",
            _build_terminal_table(df, TERMINAL_CLASSIFICATION_COLUMNS),
        ),
        (
            "TABLE 3: PU ranking metrics",
            _build_terminal_table(df, TERMINAL_PU_RANKING_COLUMNS),
        ),
    ]
    return "\n\n".join(
        f"[{title}]\n{table.to_string(index=True)}"
        for title, table in tables
    )


def format_mean_std(x: np.ndarray) -> str:
    x = np.asarray(x, dtype=float)
    if len(x) <= 1:
        return f"{np.nanmean(x):.6f}±0.000000"
    return f"{np.nanmean(x):.6f}±{np.nanstd(x, ddof=1):.6f}"


def build_loader(
    ds,
    indices,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
):
    subset = torch.utils.data.Subset(ds, indices)
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        generator=g if shuffle else None,
    )


def shutdown_loader(loader) -> None:
    """Close a completed loader iterator without changing sampling/order."""
    if loader is None:
        return
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        try:
            iterator._shutdown_workers()
        finally:
            loader._iterator = None


def run_epoch(model, loader, optimizer, device, train: bool, max_grad_norm: float,
              desc: str = "", progress: bool = True, max_batches: int = 0,
              soft_targets_by_index: Optional[np.ndarray] = None,
              stage2_pu_balance_mode: str = "none"):
    model.train(train)
    model.rnafm_model.eval()
    total_loss, total_n = 0.0, 0
    total_batches = min(len(loader), max_batches) if max_batches > 0 else len(loader)
    iterator = tqdm(loader, desc=desc, leave=True, dynamic_ncols=True,
                    total=total_batches) if progress else loader
    for step, batch in enumerate(iterator, start=1):
        labels = batch["label"].to(device)
        cgr = batch["cgr"].to(device)
        structure = batch["structure"].to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        logits = model(batch["sequence"], cgr, structure=structure)
        if train and soft_targets_by_index is not None:
            indices = batch["dataset_index"].numpy().astype(int)
            targets = torch.as_tensor(soft_targets_by_index[indices],
                                      dtype=torch.float32, device=device)
            loss = compute_stage2_pu_loss(logits, targets, labels, stage2_pu_balance_mode)
        else:
            loss = F.binary_cross_entropy_with_logits(logits, labels)
        if train:
            loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_grad_norm)
            optimizer.step()
        count = labels.numel()
        total_loss += float(loss.detach().cpu()) * count
        total_n += count
        if max_batches > 0 and step >= max_batches:
            break
    return total_loss / max(total_n, 1)


def predict(model, loader, device, desc: str = "", progress: bool = True,
            max_batches: int = 0, return_features: bool = False):
    model.eval()
    model.rnafm_model.eval()
    probs, labels, mods, record_ids, seqnames, indices = [], [], [], [], [], []
    features_out = []
    total_batches = min(len(loader), max_batches) if max_batches > 0 else len(loader)
    iterator = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True,
                    total=total_batches) if progress else loader
    with torch.no_grad():
        for step, batch in enumerate(iterator, start=1):
            output = model(batch["sequence"], batch["cgr"].to(device),
                           structure=batch["structure"].to(device),
                           return_features=return_features)
            if return_features:
                logits, features = output
                features_out.append(features.detach().cpu())
            else:
                logits = output
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(batch["label"].cpu().numpy())
            mods.append(batch["mod_id"].cpu().numpy())
            record_ids.extend(batch["record_id"])
            seqnames.extend(batch["seqnames"])
            indices.append(batch["dataset_index"].cpu().numpy())
            if max_batches > 0 and step >= max_batches:
                break
    result = {
        "prob": np.concatenate(probs), "label": np.concatenate(labels).astype(int),
        "mod_id": np.concatenate(mods).astype(int), "record_id": np.array(record_ids),
        "seqnames": np.array(seqnames), "dataset_index": np.concatenate(indices).astype(int),
    }
    if return_features:
        result["features"] = torch.cat(features_out)
    return result


def pred_to_df(pred: Dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame({
        "record_id": pred["record_id"], "seqnames": pred["seqnames"],
        "label": pred["label"], "prob": pred["prob"],
        "mod_id": pred["mod_id"],
        "mod_name": [ID_TO_MOD[int(x)] for x in pred["mod_id"]],
        "dataset_index": pred["dataset_index"],
    })


def evaluation_labels_for_prediction(dataset, pred: Dict[str, np.ndarray]) -> np.ndarray:
    """Masked entry evaluates with true labels; training always sees observed labels."""
    observed = np.asarray(pred["label"], dtype=int)
    if os.environ.get("PU_MASKED_ENTRY", "0") != "1":
        return observed
    if "true_label" not in dataset.df.columns:
        raise RuntimeError("masked evaluation requires preserved true_label")
    indices = np.asarray(pred["dataset_index"], dtype=int)
    dataset_observed = dataset.df.observed_label.to_numpy(dtype=int)[indices]
    if not np.array_equal(dataset_observed, observed):
        raise AssertionError("masked prediction labels are not observed labels")
    return dataset.df.true_label.to_numpy(dtype=int)[indices]


def _is_rnafm_parameter_name(name: str) -> bool:
    """Recognize both direct and canonical wrapped R005 parameter paths."""
    return name.startswith("rnafm_model.") or ".rnafm_model." in name


CHECKPOINT_FORMAT_VERSION = 1
PREDICTION_HEAD_PARAMETER_COUNT = 778177
PREDICTION_HEAD_STATE_KEY_COUNT = 26


def _tensor_hash(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _state_schema_hash(state: Dict[str, torch.Tensor]) -> str:
    schema = [
        (name, list(state[name].shape), str(state[name].dtype))
        for name in sorted(state)
    ]
    raw = json.dumps(schema, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _prediction_head_contract(model) -> Tuple[torch.nn.Module, Dict[str, torch.Tensor]]:
    head = getattr(model, "classifier", None)
    if head is None or head.__class__.__name__ != "ChannelAdaptiveFusionHead":
        observed = None if head is None else head.__class__.__name__
        raise RuntimeError(
            "checkpoint requires the default ChannelAdaptiveFusionHead, "
            f"got {observed}"
        )
    parameter_count = sum(parameter.numel() for parameter in head.parameters())
    if parameter_count != PREDICTION_HEAD_PARAMETER_COUNT:
        raise RuntimeError(
            "prediction head parameter count mismatch: "
            f"{parameter_count} != {PREDICTION_HEAD_PARAMETER_COUNT}"
        )
    state = head.state_dict()
    if len(state) != PREDICTION_HEAD_STATE_KEY_COUNT:
        raise RuntimeError(
            "prediction head state key count mismatch: "
            f"{len(state)} != {PREDICTION_HEAD_STATE_KEY_COUNT}"
        )
    return head, state


def _prediction_head_state_paths(
    model,
    full_state: Dict[str, torch.Tensor],
) -> Dict[str, List[str]]:
    _, head_state = _prediction_head_contract(model)
    expected_aliases = 1
    paths: Dict[str, List[str]] = {}
    for suffix in head_state:
        marker = f".classifier.{suffix}"
        candidates = sorted(
            name
            for name in full_state
            if name == f"classifier.{suffix}" or name.endswith(marker)
        )
        if len(candidates) != expected_aliases:
            raise RuntimeError(
                "prediction head state alias count mismatch for "
                f"{suffix}: {len(candidates)} != {expected_aliases}"
            )
        paths[suffix] = candidates
    return paths


def _validate_prediction_head_aliases(
    model,
    state: Dict[str, torch.Tensor],
) -> None:
    target_state = model.state_dict()
    for suffix, paths in _prediction_head_state_paths(model, target_state).items():
        missing = [name for name in paths if name not in state]
        if missing:
            raise RuntimeError(
                f"prediction head checkpoint keys missing for {suffix}: {missing}"
            )
        reference = state[paths[0]].detach().cpu()
        unequal = [
            name for name in paths[1:]
            if not torch.equal(state[name].detach().cpu(), reference)
        ]
        if unequal:
            raise RuntimeError(
                f"prediction head alias tensors differ for {suffix}: {unequal}"
            )


def _checkpoint_contract(model) -> Dict[str, Any]:
    full_state = model.state_dict()
    _, head_state = _prediction_head_contract(model)
    trainable_parameter_keys = sorted(
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    trainable_rnafm_keys = sorted(
        name for name in trainable_parameter_keys
        if _is_rnafm_parameter_name(name)
    )
    saved_keys = sorted(
        name for name in full_state
        if not _is_rnafm_parameter_name(name) or name in trainable_rnafm_keys
    )
    excluded_rnafm_keys = sorted(set(full_state) - set(saved_keys))
    saved_state = {name: full_state[name] for name in saved_keys}
    missing_trainable = set(trainable_parameter_keys) - set(saved_keys)
    if missing_trainable:
        raise RuntimeError(
            f"trainable parameters excluded from checkpoint: {sorted(missing_trainable)}"
        )
    _prediction_head_state_paths(model, full_state)
    return {
        "full_state": full_state,
        "saved_keys": saved_keys,
        "excluded_rnafm_keys": excluded_rnafm_keys,
        "trainable_parameter_keys": trainable_parameter_keys,
        "trainable_rnafm_keys": trainable_rnafm_keys,
        "model_state_schema_sha256": _state_schema_hash(saved_state),
        "prediction_head_schema_sha256": _state_schema_hash(head_state),
    }


def _audit_checkpoint_payload(model, payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise RuntimeError("checkpoint payload must be a mapping")
    if int(payload.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
        raise RuntimeError(
            "checkpoint format version mismatch"
        )
    contract = _checkpoint_contract(model)
    state = payload.get("model_state_dict")
    if not isinstance(state, dict) or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor)
        for name, value in state.items()
    ):
        raise RuntimeError("checkpoint model_state_dict is missing or invalid")
    expected_keys = set(contract["saved_keys"])
    observed_keys = set(state)
    missing = sorted(expected_keys - observed_keys)
    unexpected = sorted(observed_keys - expected_keys)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint state key mismatch: missing={missing} unexpected={unexpected}"
        )
    target_state = contract["full_state"]
    incompatible = {
        name: {
            "checkpoint_shape": tuple(state[name].shape),
            "target_shape": tuple(target_state[name].shape),
            "checkpoint_dtype": str(state[name].dtype),
            "target_dtype": str(target_state[name].dtype),
        }
        for name in contract["saved_keys"]
        if state[name].shape != target_state[name].shape
        or state[name].dtype != target_state[name].dtype
    }
    if incompatible:
        raise RuntimeError(f"checkpoint tensor schema mismatch: {incompatible}")
    if payload.get("model_state_schema_sha256") != contract["model_state_schema_sha256"]:
        raise RuntimeError("checkpoint model state schema hash mismatch")
    if (
        payload.get("prediction_head_schema_sha256")
        != contract["prediction_head_schema_sha256"]
    ):
        raise RuntimeError("checkpoint prediction head schema hash mismatch")
    recorded_hashes = payload.get("state_tensor_hashes")
    actual_hashes = {name: _tensor_hash(state[name]) for name in contract["saved_keys"]}
    if recorded_hashes != actual_hashes:
        raise RuntimeError("checkpoint tensor hash audit failed")
    if payload.get("saved_trainable_parameter_keys") != contract["trainable_parameter_keys"]:
        raise RuntimeError("checkpoint trainable parameter key audit failed")
    if payload.get("saved_trainable_rnafm_params") != contract["trainable_rnafm_keys"]:
        raise RuntimeError("checkpoint trainable RNA-FM key audit failed")
    _validate_prediction_head_aliases(model, state)
    return contract


def _load_checkpoint_payload(path: Path) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def save_checkpoint_without_rnafm(model, path: Path, extra: Dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    contract = _checkpoint_contract(model)
    full_state = contract["full_state"]
    state = {
        name: full_state[name].detach().cpu().clone()
        for name in contract["saved_keys"]
    }
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": state,
        "model_state_schema_sha256": contract["model_state_schema_sha256"],
        "prediction_head_schema_sha256": contract["prediction_head_schema_sha256"],
        "state_tensor_hashes": {
            name: _tensor_hash(value) for name, value in state.items()
        },
        "saved_trainable_parameter_keys": contract["trainable_parameter_keys"],
        "saved_trainable_rnafm_params": contract["trainable_rnafm_keys"],
    }
    extra = dict(extra)
    protected = set(payload) & set(extra)
    if protected:
        raise ValueError(
            f"checkpoint metadata cannot override protected keys: {sorted(protected)}"
        )
    payload.update(extra)

    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(file_descriptor)
    try:
        torch.save(payload, temporary_path)
        with open(temporary_path, "rb") as handle:
            os.fsync(handle.fileno())
        temporary_payload = _load_checkpoint_payload(Path(temporary_path))
        _audit_checkpoint_payload(model, temporary_payload)
        os.replace(temporary_path, path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)

    persisted_payload = _load_checkpoint_payload(path)
    _audit_checkpoint_payload(model, persisted_payload)


def load_checkpoint_without_rnafm(model, path: Path):
    checkpoint = _load_checkpoint_payload(Path(path))
    contract = _audit_checkpoint_payload(model, checkpoint)
    state = checkpoint["model_state_dict"]
    incompatible = model.load_state_dict(state, strict=False)
    observed_missing = set(incompatible.missing_keys)
    allowed_missing = set(contract["excluded_rnafm_keys"])
    observed_unexpected = set(incompatible.unexpected_keys)
    if observed_missing != allowed_missing or observed_unexpected:
        raise RuntimeError(
            "strict checkpoint restore whitelist failed: "
            f"missing={sorted(observed_missing)} "
            f"allowed={sorted(allowed_missing)} "
            f"unexpected={sorted(observed_unexpected)}"
        )
    restored = model.state_dict()
    unequal = [
        name for name, value in state.items()
        if not torch.equal(restored[name].detach().cpu(), value.detach().cpu())
    ]
    if unequal:
        raise RuntimeError(f"checkpoint tensors were not exactly restored: {unequal}")
    _validate_prediction_head_aliases(model, restored)


def validate_chromosome_folds() -> Dict[str, int]:
    chrom_to_fold = {}
    for fold_id, chroms in CHROMOSOME_FOLDS.items():
        for chrom in chroms:
            if chrom in chrom_to_fold:
                raise ValueError(
                    f"Chromosome {chrom} appears in both fold "
                    f"{chrom_to_fold[chrom]} and fold {fold_id}"
                )
            chrom_to_fold[chrom] = int(fold_id)
    overlap = set(chrom_to_fold) & set(TEST_CHROMOSOMES)
    if overlap:
        raise ValueError(
            f"TEST_CHROMOSOMES overlap with CHROMOSOME_FOLDS: {sorted(overlap)}"
        )
    return chrom_to_fold


def dataset_seqnames(ds) -> np.ndarray:
    if not hasattr(ds, "df") or "seqnames" not in ds.df.columns:
        raise ValueError("chromosome mode requires Dataset/DataFrame column: seqnames")
    return ds.df["seqnames"].astype(str).values


def validate_chromosome_datasets(trainval_ds, test_ds) -> Dict[str, int]:
    chrom_to_fold = validate_chromosome_folds()
    trainval_chroms = set(dataset_seqnames(trainval_ds))
    test_chroms = set(dataset_seqnames(test_ds))

    leaked_test_chroms = trainval_chroms & TEST_CHROMOSOMES
    if leaked_test_chroms:
        raise ValueError(
            "Train+Val contains independent Test chromosomes: "
            f"{sorted(leaked_test_chroms)}"
        )

    bad_test_chroms = test_chroms - TEST_CHROMOSOMES
    if bad_test_chroms:
        raise ValueError(
            "Test contains chromosomes outside chr8/chr9: "
            f"{sorted(bad_test_chroms)}"
        )

    unknown_train_chroms = trainval_chroms - set(chrom_to_fold)
    if unknown_train_chroms:
        raise ValueError(
            "Train+Val contains chromosomes outside CHROMOSOME_FOLDS: "
            f"{sorted(unknown_train_chroms)}"
        )

    return chrom_to_fold


def chromosome_outer_splits(trainval_ds, test_ds):
    chrom_to_fold = validate_chromosome_datasets(trainval_ds, test_ds)
    seqnames = dataset_seqnames(trainval_ds)
    sample_folds = np.array([chrom_to_fold[x] for x in seqnames], dtype=int)
    indices = np.arange(len(trainval_ds), dtype=int)

    splits = []
    for fold_id in sorted(CHROMOSOME_FOLDS):
        val_idx = indices[sample_folds == fold_id]
        train_idx = indices[sample_folds != fold_id]
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(
                f"Empty chromosome split for fold {fold_id}: "
                f"train={len(train_idx)}, val={len(val_idx)}"
            )
        splits.append((fold_id, train_idx, val_idx))
    return splits


def label_counts_for_indices(ds, indices) -> Dict[str, int]:
    labels = ds.df.iloc[np.asarray(indices, dtype=int)]["label"].astype(int).values
    return {
        "P": int((labels == 1).sum()),
        "U": int((labels == 0).sum()),
    }


def print_chromosome_fold_report(fold_id, train_idx, val_idx, trainval_ds, test_ds) -> None:
    train_chroms = sorted(set(dataset_seqnames(trainval_ds)[np.asarray(train_idx, dtype=int)]))
    val_chroms = sorted(set(dataset_seqnames(trainval_ds)[np.asarray(val_idx, dtype=int)]))
    test_chroms = sorted(set(dataset_seqnames(test_ds)))
    train_counts = label_counts_for_indices(trainval_ds, train_idx)
    val_counts = label_counts_for_indices(trainval_ds, val_idx)
    print("=" * 100)
    print(f"[CHROMOSOME OUTER FOLD] {fold_id}")
    print(f"train chromosomes: {train_chroms}")
    print(f"validation chromosomes: {val_chroms}")
    print(f"train sample count: {len(train_idx)}")
    print(f"validation sample count: {len(val_idx)}")
    print(f"train P/U count: P={train_counts['P']} U={train_counts['U']}")
    print(f"validation P/U count: P={val_counts['P']} U={val_counts['U']}")
    print(f"test chromosomes: {test_chroms}")
    print(f"test sample count: {len(test_ds)}")
    print("=" * 100)


def make_model(trainval_ds, test_ds, rnafm_model, batch_converter, args, device):
    cgr_dim = int(trainval_ds.local_feature_dim)
    if int(test_ds.local_feature_dim) != cgr_dim:
        raise ValueError("Train/Test local feature dimensions differ")
    if rnafm_model is None or batch_converter is None:
        raise RuntimeError("RNA-FM model and batch converter must be loaded")
    model = Model(rnafm_model, batch_converter, device, cgr_dim).to(device)
    model.rnafm_model.eval()
    return model


def make_optimizer(model, args):
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    return optimizer, parameters, []


def print_trainable_param_summary(model, fold_id, stage_name):
    base_count = 0
    rnafm_count = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_rnafm_parameter_name(name):
            rnafm_count += p.numel()
        else:
            base_count += p.numel()
    print(
        f"[FOLD {fold_id}][{stage_name}] trainable params: "
        f"base={base_count} | rnafm={rnafm_count} | total={base_count + rnafm_count}",
        flush=True,
    )


def train_one_fold(
    fold_id,
    train_idx,
    val_idx,
    trainval_ds,
    test_ds,
    rnafm_model,
    batch_converter,
    args,
    device,
    run_dir,
    soft_targets_by_index=None,
    global_pu_metadata=None,
    positive_masking_metadata=None,
):
    
    fold_dir = run_dir / f"fold{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    stage2_seed = int(args.seed) + int(fold_id)
    stage2_loader_seed = int(args.seed) + int(fold_id)
    seed_everything(stage2_seed)
    training_mode = "global_oof_pu" if soft_targets_by_index is not None else "supervised"

    if int(args.use_pu) == 1 and soft_targets_by_index is None:
        raise ValueError("use_pu=1 requires global soft_targets_by_index before Stage 2")

    train_loader = build_loader(trainval_ds, train_idx, args.batch_size,
                                True, args.num_workers, stage2_loader_seed)
    val_loader = build_loader(trainval_ds, val_idx, args.batch_size,
                              False, args.num_workers, stage2_loader_seed)
    test_loader = torch.utils.data.DataLoader(test_ds,batch_size=args.batch_size,shuffle=False,
                                              num_workers=args.num_workers, 
                                              collate_fn=collate_fn,
                                              pin_memory=torch.cuda.is_available())

    model = make_model(
        trainval_ds,
        test_ds,
        rnafm_model,
        batch_converter,
        args,
        device,
    )
    print_trainable_param_summary(
        model,
        fold_id,
        training_mode,
    )
    optimizer, _, _ = make_optimizer(model, args)

    best_score, best_epoch, bad_epochs = -1e18, -1, 0
    best_path = fold_dir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            train=True,
            max_grad_norm=args.max_grad_norm,
            desc=f"{args.target_mod} fold{fold_id} epoch{epoch} train",
            progress=bool(args.progress),
            max_batches=args.debug_max_train_batches,
            soft_targets_by_index=soft_targets_by_index,
            stage2_pu_balance_mode=args.stage2_pu_balance_mode,
        )

        val_loss = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            train=False,
            max_grad_norm=args.max_grad_norm,
            desc=f"{args.target_mod} fold{fold_id} epoch{epoch} val_loss",
            progress=bool(args.progress),
            max_batches=args.debug_max_eval_batches,
        )
        val_pred = predict(
            model,
            val_loader,
            device,
            desc=f"{args.target_mod} fold{fold_id} epoch{epoch} val_pred",
            progress=bool(args.progress),
            max_batches=args.debug_max_eval_batches,
        )
        val_metrics = binary_metrics(
            evaluation_labels_for_prediction(trainval_ds, val_pred),
            val_pred["prob"],
            args.fixed_threshold,
        )

        score = val_metrics["auroc"] if args.early_metric == "auroc" else val_metrics["aupr"]

        history.append({
            "fold": fold_id,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auroc": val_metrics["auroc"],
            "val_aupr": val_metrics["aupr"],
            "val_mcc_fixed0p5": val_metrics["mcc"],
            "val_precision_fixed0p5": val_metrics["precision"],
            "val_recall_fixed0p5": val_metrics["recall"],
            "val_f1_fixed0p5": val_metrics["f1"],
            "early_score": score,
        })

        improved = score > (best_score + args.min_delta)
        if improved:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            save_checkpoint_without_rnafm(
                model,
                best_path,
                {
                    "args": vars(args),
                    "fold": fold_id,
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                    "training_mode": training_mode,
                    "global_c_raw": (
                        None
                        if global_pu_metadata is None
                        else global_pu_metadata.get("c_raw")
                    ),
                    "global_c_clipped": (
                        None
                        if global_pu_metadata is None
                        else global_pu_metadata.get("c_clipped")
                    ),
                },
            )
            tag = " *best*"
        else:
            bad_epochs += 1
            tag = ""

        print(
            f"Fold {fold_id} | Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"val_auroc={val_metrics['auroc']:.6f} | "
            f"val_aupr={val_metrics['aupr']:.6f} | "
            f"val_mcc@0.5={val_metrics['mcc']:.6f} | "
            f"val_f1@0.5={val_metrics['f1']:.6f} | "
            f"bad={bad_epochs}/{args.patience} | "
            f"time={time.time()-t0:.1f}s{tag}",
            flush=True,
        )

        pd.DataFrame(history).to_csv(fold_dir / "history.tsv", sep="\t", index=False)

        if bad_epochs >= args.patience:
            print(f"[EARLY_STOP] fold={fold_id}, best_epoch={best_epoch}, best_score={best_score:.6f}", flush=True)
            break

    load_checkpoint_without_rnafm(model, best_path)
    val_pred = predict(
        model,
        val_loader,
        device,
        desc=f"{args.target_mod} fold{fold_id} final val_pred",
        progress=bool(args.progress),
        max_batches=args.debug_max_eval_batches,
    )

    shutdown_loader(train_loader)
    shutdown_loader(val_loader)

    pred_to_df(val_pred).to_csv(fold_dir / "val_predictions.tsv", sep="\t", index=False)

    if args.threshold_mode in {"mcc", "f1"}:
        threshold, threshold_detail, threshold_curve = choose_single_threshold(
            evaluation_labels_for_prediction(trainval_ds, val_pred),
            val_pred["prob"],
            target_mod=args.target_mod,
            mode=args.threshold_mode,
            t_min=args.threshold_min,
            t_max=args.threshold_max,
            t_step=args.threshold_step,
        )
    elif args.threshold_mode == "fixed":
        threshold, threshold_detail, threshold_curve = choose_single_threshold(
            evaluation_labels_for_prediction(trainval_ds, val_pred),
            val_pred["prob"],
            target_mod=args.target_mod,
            mode="fixed",
            t_min=args.fixed_threshold,
            t_max=args.fixed_threshold,
            t_step=1.0,
        )
    else:
        raise ValueError(f"Unknown threshold_mode: {args.threshold_mode}")

    # Independent Test is first inferred only after the best checkpoint has
    # been reloaded and the Validation-selected threshold is fully fixed.
    test_pred = predict(
        model,
        test_loader,
        device,
        desc=f"{args.target_mod} fold{fold_id} final test_pred",
        progress=bool(args.progress),
        max_batches=args.debug_max_eval_batches,
    )
    shutdown_loader(test_loader)
    pred_to_df(test_pred).to_csv(
        fold_dir / "test_predictions.tsv",
        sep="\t",
        index=False,
    )

    threshold_curve.to_csv(fold_dir / "val_threshold_curve.tsv", sep="\t", index=False)

    (fold_dir / "threshold_detail.json").write_text(
        json.dumps(threshold_detail, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    test_df, test_row = evaluate_single_mod(
        test_pred,
        threshold=threshold,
        target_mod=args.target_mod,
    )

    test_df.insert(0, "fold", fold_id)
    test_df.insert(1, "training_mode", training_mode)
    mask_metadata = positive_masking_metadata or {}
    test_df["positive_mask_rate"] = float(args.positive_mask_rate)
    test_df["positive_mask_seed"] = int(args.positive_mask_seed)
    test_df["actual_positive_mask_rate"] = mask_metadata.get("actual_positive_mask_rate", 0.0)
    test_df["n_original_positive"] = mask_metadata.get("n_original_positive", np.nan)
    test_df["n_hidden_positive"] = mask_metadata.get("n_hidden_positive", np.nan)
    test_df["n_observed_positive"] = mask_metadata.get("n_observed_positive", np.nan)
    test_df["n_observed_unlabeled"] = mask_metadata.get("n_observed_unlabeled", np.nan)
    test_df["observed_p_to_u_ratio"] = mask_metadata.get("observed_p_to_u_ratio", np.nan)
    test_df["stage2_pu_balance_mode"] = args.stage2_pu_balance_mode
    test_df["enable_pu_recovery_eval"] = int(args.enable_pu_recovery_eval)
    test_df["expected_c"] = mask_metadata.get("expected_c", 1.0 - float(args.positive_mask_rate))
    test_df["global_c_raw"] = (
        np.nan
        if global_pu_metadata is None
        else global_pu_metadata.get("c_raw", np.nan)
    )
    test_df["global_c_clipped"] = (
        np.nan
        if global_pu_metadata is None
        else global_pu_metadata.get("c_clipped", np.nan)
    )
    test_df.to_csv(fold_dir / "test_result.tsv", sep="\t", index=False)

    model_desc = (
        "RNA-FM(frozen; layers 3/6/9/12) + CNN(k5) + "
        "onehot+CGR-state MultiScaleConvBiLSTM(k3/7/15) + "
        "RiNALMo pair geometry + center/mean/max/attention pooling + "
        "channel-adaptive fusion prediction head"
    )

    txt = (
        f"TITLE: FOLD{fold_id}_SINGLE_MOD_INDEPENDENT_TEST\n\n"
        f"target_mod: {args.target_mod}\n"
        f"training_mode: {training_mode}\n"
        f"pu_protocol: {'global 5-fold OOF Stage 1 + global c + Stage 2 chromosome CV' if training_mode == 'global_oof_pu' else 'disabled'}\n"
        f"positive_mask_rate: {args.positive_mask_rate}\n"
        f"positive_mask_seed: {args.positive_mask_seed}\n"
        f"actual_positive_mask_rate: {test_df['actual_positive_mask_rate'].iloc[0]}\n"
        f"n_hidden_positive: {test_df['n_hidden_positive'].iloc[0]}\n"
        f"stage2_pu_balance_mode: {args.stage2_pu_balance_mode}\n"
        f"enable_pu_recovery_eval: {args.enable_pu_recovery_eval}\n"
        f"expected_c: {test_df['expected_c'].iloc[0]}\n"
        f"global_c_raw: {test_df['global_c_raw'].iloc[0]}\n"
        f"global_c_clipped: {test_df['global_c_clipped'].iloc[0]}\n"
        f"stage2_train_targets: {'global OOF PU soft targets' if training_mode == 'global_oof_pu' else 'observed 0/1 labels'}\n"
        f"stage2_validation_labels: observed 0/1 labels\n"
        f"test_uses_c_or_soft_targets: False\n"
        f"model: {model_desc}\n"
        f"struct_root: {args.struct_root}\n"
        f"input_window_len: 501\n"
        f"seq_len_used: 201\n"
        f"threshold_mode: {args.threshold_mode}\n"
        f"threshold: {threshold:.6f}\n\n"
        + format_result_df(test_df.drop(columns=["fold"]))
    )

    (fold_dir / "FOLD_SINGLE_MOD_RESULT_SUMMARY.txt").write_text(txt, encoding="utf-8")
    terminal_txt = (
        f"TITLE: FOLD{fold_id}_SINGLE_MOD_INDEPENDENT_TEST\n\n"
        + format_terminal_result_tables(test_df.drop(columns=["fold"]))
    )
    print(terminal_txt, flush=True)

    return test_df


def summarize(all_df: pd.DataFrame, run_dir: Path, name: str, threshold_mode: str, use_pu: int):
    metric_cols = [
        "test_auroc",
        "test_aupr",
        "test_acc",
        "test_mcc",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_sn",
        "test_sp",
        "test_precision_at_top1pct",
        "test_precision_at_top5pct",
        "test_precision_at_top10pct",
        "test_precision_at_top20pct",
        "test_precision_at_top30pct",
        "test_precision_at_top40pct",
        "test_precision_at_top50pct",
        "test_pu_score",
        "predicted_positive_rate",
    ]
    rows = []
    context_cols = [
        "positive_mask_rate",
        "positive_mask_seed",
        "actual_positive_mask_rate",
        "n_original_positive",
        "n_hidden_positive",
        "n_observed_positive",
        "n_observed_unlabeled",
        "observed_p_to_u_ratio",
        "stage2_pu_balance_mode",
        "enable_pu_recovery_eval",
        "expected_c",
        "global_c_raw",
        "global_c_clipped",
    ]
    for mod_name, sub in all_df.groupby("mod_name", sort=False):
        row = {"mod_name": mod_name}
        for c in context_cols:
            if c in sub.columns:
                values = sub[c].drop_duplicates()
                row[c] = values.iloc[0] if len(values) == 1 else "|".join(values.astype(str))
        for c in metric_cols:
            vals = pd.to_numeric(sub[c], errors="coerce").dropna().values
            row[c] = format_mean_std(vals)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(run_dir / f"FINAL_5FOLD_{name}_MEAN_STD_6DEC.tsv", sep="\t", index=False)
    txt = (
        f"TITLE: FINAL_5FOLD_{name}_MEAN_STD_6DEC\n\n"
        f"cv_protocol: Train+Val chromosome-grouped 5-fold; "
        f"independent Test evaluated in each fold.\n\n"
        f"threshold_mode: {threshold_mode}\n\n"
        f"values: mean±std over cross-validation independent-test evaluations; "
        f"rounded to 6 decimals.\n\n"
        + summary.to_csv(sep="\t", index=False)
    )
    (run_dir / f"FINAL_5FOLD_{name}_MEAN_STD_6DEC.txt").write_text(txt, encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"[FINAL {name} MEAN±STD]")
    print(format_terminal_result_tables(summary))
    print("=" * 100)


def resolve_mod_paths(args, target_mod: str) -> Dict[str, str]:
    data_dir = Path(args.data_root) / target_mod
    paths = {split.lower() + "_path": data_dir / f"{split}_501.parquet"
             for split in ("Train", "Val", "Test")}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return {name: str(path) for name, path in paths.items()}


def precheck_structure_root(args, target_mods: List[str]) -> None:
    for mod_name in target_mods:
        for split in ("Train", "Val", "Test"):
            path = Path(args.struct_root) / mod_name / f"{split}_201.npy"
            if not path.is_file():
                raise FileNotFoundError(path)


def main():
    masked_entry = os.environ.get("PU_MASKED_ENTRY", "0") == "1"
    parser = argparse.ArgumentParser(description="Train the fixed 201 nt PU-ModPred model")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--target_mod", default="all", choices=["all", "m6A", "m5C", "A_to_I"])
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--struct_root", type=Path, default=DEFAULT_STRUCT_ROOT)
    parser.add_argument("--rnafm_dir", type=Path, default=DEFAULT_RNAFM_DIR)
    parser.add_argument("--run_root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--use_pu", type=int, default=int(masked_entry), choices=[0, 1])
    parser.add_argument("--positive_mask_rate", type=float, default=0.1 if masked_entry else 0.0)
    parser.add_argument("--positive_mask_seed", type=int, default=42)
    parser.add_argument("--fold", default="all", choices=["all", "1", "2", "3", "4", "5"])
    parser.add_argument("--fold_limit", type=int, default=0)
    parser.add_argument("--dry_run_folds", type=int, default=0, choices=[0, 1])
    parser.add_argument("--cpu_threads", default="auto")
    parser.add_argument("--num_workers", default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min_delta", type=float, default=0.0005)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--early_metric", default="auroc", choices=["auroc", "aupr"])
    parser.add_argument("--threshold_mode", default="mcc", choices=["mcc", "f1", "fixed"])
    parser.add_argument("--fixed_threshold", type=float, default=0.5)
    parser.add_argument("--threshold_min", type=float, default=0.01)
    parser.add_argument("--threshold_max", type=float, default=0.99)
    parser.add_argument("--threshold_step", type=float, default=0.01)
    parser.add_argument("--pu_stage1_epochs", type=int, default=10)
    parser.add_argument("--head_epochs", type=int, default=10)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--head_batch_size", type=int, default=256)
    parser.add_argument("--stage2_pu_balance_mode", default="none", choices=["none", "group_mean"])
    parser.add_argument("--enable_pu_recovery_eval", type=int, default=0, choices=[0, 1])
    parser.add_argument("--pu_recovery_thresholds", default="0.5,0.7,0.9")
    parser.add_argument("--save_stage1_checkpoints", type=int, default=0, choices=[0, 1])
    parser.add_argument("--progress", type=int, default=1, choices=[0, 1])
    parser.add_argument("--debug_max_train_batches", type=int, default=0)
    parser.add_argument("--debug_max_eval_batches", type=int, default=0)
    args = parser.parse_args()

    cpu_config = choose_cpu_config(args.cpu_threads, args.num_workers)
    args.cpu_threads = int(cpu_config["selected_cpu_threads"])
    args.num_workers = int(cpu_config["selected_num_workers"])
    torch.set_num_threads(args.cpu_threads)
    try:
        torch.set_num_interop_threads(max(1, min(4, args.cpu_threads)))
    except RuntimeError:
        pass
    print(f"[CPU_CONFIG] {json.dumps(cpu_config, ensure_ascii=False)}", flush=True)
    print(f"[FD_LIMIT] {json.dumps(raise_nofile_soft_limit(65536))}", flush=True)

    if masked_entry:
        args.positive_mask_rate = parse_positive_mask_rate(args.positive_mask_rate)
        if args.use_pu != 1:
            raise ValueError("main_masked_naive.py requires --use_pu 1")
    if not (0 <= args.positive_mask_rate < 1):
        raise ValueError("positive_mask_rate must be in [0, 1)")
    if args.use_pu == 0 and args.positive_mask_rate != 0:
        raise ValueError("positive masking requires --use_pu 1")
    if args.stage2_pu_balance_mode == "group_mean" and args.use_pu != 1:
        raise ValueError("group_mean requires PU training")
    if args.enable_pu_recovery_eval and (args.use_pu != 1 or args.positive_mask_rate <= 0):
        raise ValueError("PU recovery evaluation requires a positive mask rate")
    parse_recovery_thresholds(args.pu_recovery_thresholds)
    if args.fold_limit < 0 or args.fold_limit > 5:
        raise ValueError("fold_limit must be in [0, 5]")
    if args.pu_stage1_epochs <= 0 or args.head_epochs <= 0 or args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.threshold_min > args.threshold_max or args.threshold_step <= 0:
        raise ValueError("invalid threshold grid")
    if args.debug_max_train_batches < 0 or args.debug_max_eval_batches < 0:
        raise ValueError("debug batch limits must be nonnegative")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = "" if args.run_name is None else "_" + str(args.run_name).strip().replace(" ", "_")
    args.run_name = f"{timestamp}_seq201{name}"
    requested_mod = args.target_mod
    target_mods = ["m6A", "m5C", "A_to_I"] if requested_mod == "all" else [requested_mod]
    dry_run = bool(args.dry_run_folds)
    if not dry_run:
        precheck_structure_root(args, target_mods)
    seed_everything(args.seed)
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    root_run_dir = Path(args.run_root) / args.run_name
    root_run_dir.mkdir(parents=True, exist_ok=True)
    (root_run_dir / "args.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[RUN] {args.run_name} mods={target_mods} device={device}", flush=True)
    if dry_run:
        rnafm_model = batch_converter = None
    else:
        rnafm_model, _, batch_converter = load_rnafm(str(args.rnafm_dir), device)

    all_mod_results = []
    for target_mod in target_mods:
        args.target_mod = target_mod
        paths = resolve_mod_paths(args, target_mod)
        run_dir = root_run_dir / target_mod if requested_mod == "all" else root_run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "args.json").write_text(
            json.dumps(vars(args), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        trainval_ds = RNAModDataset(
            [paths["train_path"], paths["val_path"]], target_mod=target_mod,
            struct_root=args.struct_root, load_structure=not dry_run)
        test_ds = RNAModDataset(
            [paths["test_path"]], target_mod=target_mod,
            struct_root=args.struct_root, load_structure=not dry_run)
        test_labels_before = test_ds.df["label"].astype(int).copy()
        mask_metadata = apply_chromosome_stratified_positive_mask(
            trainval_ds, positive_mask_rate=args.positive_mask_rate,
            positive_mask_seed=args.positive_mask_seed, target_mod=target_mod,
            run_dir=run_dir)
        if not test_ds.df["label"].astype(int).equals(test_labels_before):
            raise RuntimeError("Independent Test labels changed during masking")
        fold_splits = chromosome_outer_splits(trainval_ds, test_ds)
        if args.fold != "all":
            fold_splits = [fold for fold in fold_splits if fold[0] == int(args.fold)]
        if not fold_splits:
            raise ValueError("No chromosome folds selected")
        if dry_run:
            for fold_id, train_idx, val_idx in fold_splits:
                print_chromosome_fold_report(fold_id, train_idx, val_idx, trainval_ds, test_ds)
            continue

        soft_targets = global_metadata = None
        if args.use_pu == 1:
            _, _, soft_targets, global_metadata = run_global_pu_stage1_crossfit(
                trainval_ds, test_ds, rnafm_model, batch_converter, args, device, run_dir,
                chromosome_folds=CHROMOSOME_FOLDS,
                test_chromosomes=TEST_CHROMOSOMES,
                validate_chromosome_folds=validate_chromosome_folds,
                dataset_seqnames=dataset_seqnames,
                seed_everything=seed_everything,
                make_model=make_model,
                print_trainable_param_summary=print_trainable_param_summary,
                make_optimizer=make_optimizer,
                build_loader=build_loader,
                run_epoch=run_epoch,
                predict=predict,
                pred_to_df=pred_to_df,
                save_checkpoint_without_rnafm=save_checkpoint_without_rnafm)
            if args.enable_pu_recovery_eval:
                evaluate_hidden_positive_recovery(
                    run_dir / "global_stage1" / "global_pu_oof_samples.tsv",
                    run_dir / "pu_evaluation", positive_mask_rate=args.positive_mask_rate,
                    pu_recovery_thresholds=args.pu_recovery_thresholds,
                    estimated_global_c_raw=global_metadata.get("c_raw", np.nan),
                    estimated_global_c_clipped=global_metadata.get("c_clipped", np.nan))

        results = []
        for fold_id, train_idx, val_idx in fold_splits:
            if args.fold_limit and fold_id > args.fold_limit:
                break
            print_chromosome_fold_report(fold_id, train_idx, val_idx, trainval_ds, test_ds)
            print(f"[TARGET_MOD {target_mod}][FOLD {fold_id}] "
                  f"train={len(train_idx)} val={len(val_idx)} test={len(test_ds)}", flush=True)
            result = train_one_fold(
                fold_id, train_idx, val_idx, trainval_ds, test_ds, rnafm_model,
                batch_converter, args, device,
                run_dir / "stage2" if args.use_pu else run_dir,
                soft_targets_by_index=soft_targets,
                global_pu_metadata=global_metadata,
                positive_masking_metadata=mask_metadata)
            results.append(result)
        if not results:
            raise ValueError("No folds were run")
        all_df = pd.concat(results, ignore_index=True)
        all_df.to_csv(run_dir / "all_fold_test_results.tsv", sep="\t", index=False)
        summarize(all_df, run_dir, "SINGLE_MOD_THRESHOLD", args.threshold_mode, args.use_pu)
        if args.use_pu:
            audit_payloads = {
                "config.json": {**vars(args), "active_pu_strategy": "Unified-PU"},
                "environment.json": {
                    "python_executable": sys.executable,
                    "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
                    "device": str(device), "physical_gpu_argument": int(args.gpu),
                    "cpu_threads": int(args.cpu_threads), "num_workers": int(args.num_workers)},
                "fold_definitions.json": {str(key): sorted(value) for key, value in CHROMOSOME_FOLDS.items()},
                "runtime_summary.json": {"status": "COMPLETE", "strategy": "Unified-PU",
                                         "global_c_source": "head_mean_g",
                                         "ordinary_u_score_source": "head_mean_g",
                                         "test_used_for_training_or_selection": False},
            }
            for filename, payload in audit_payloads.items():
                (run_dir / filename).write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")
            code_paths = [Path(__file__), CODE_ROOT / "model" / "model.py"]
            code_paths.extend(sorted((CODE_ROOT / "pu").glob("*.py")))
            (run_dir / "code_hashes.json").write_text(
                json.dumps({str(p.relative_to(CODE_ROOT)): sha256_file(p)
                            for p in code_paths}, indent=2), encoding="utf-8")
        all_mod_results.append(all_df)

    if dry_run:
        return
    if len(all_mod_results) > 1:
        combined = pd.concat(all_mod_results, ignore_index=True)
        combined.to_csv(root_run_dir / "ALL_MODS_all_fold_test_results.tsv", sep="\t", index=False)
        summarize(combined, root_run_dir, "ALL_MODS_SINGLE_MOD_THRESHOLD",
                  args.threshold_mode, args.use_pu)


if __name__ == "__main__":
    main()
