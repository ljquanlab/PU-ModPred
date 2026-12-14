"""Deterministic two-of-three assignment and frozen-feature head training."""

from __future__ import annotations

import copy
import hashlib
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def excluded_head_for(record_id: str, heldout_fold: int, seed: int) -> int:
    payload = f"{int(seed)}|{int(heldout_fold)}|{str(record_id)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % 3


def build_head_assignment(
    samples: pd.DataFrame,
    *,
    heldout_fold: int,
    assignment_seed: int,
    heldout_indices: Iterable[int] = (),
) -> pd.DataFrame:
    required = {"dataset_index", "record_id", "seqnames", "observed_label"}
    missing = required - set(samples.columns)
    if missing:
        raise ValueError(f"assignment input missing columns: {sorted(missing)}")
    heldout = {int(value) for value in heldout_indices}
    if heldout & set(samples["dataset_index"].astype(int)):
        raise ValueError("held-out samples cannot enter head assignment")
    rows = []
    for row in samples.itertuples(index=False):
        label = int(row.observed_label)
        if label not in (0, 1):
            raise ValueError("observed_label must be binary")
        excluded = -1 if label == 1 else excluded_head_for(
            str(row.record_id), heldout_fold, assignment_seed
        )
        rows.append({
            "dataset_index": int(row.dataset_index),
            "record_id": str(row.record_id),
            "seqnames": str(row.seqnames),
            "observed_label": label,
            "head0_included": int(excluded != 0),
            "head1_included": int(excluded != 1),
            "head2_included": int(excluded != 2),
            "excluded_head": "P_ALL" if excluded < 0 else f"Head{excluded}",
            "heldout_fold": int(heldout_fold),
            "assignment_seed": int(assignment_seed),
        })
    result = pd.DataFrame(rows).sort_values("dataset_index").reset_index(drop=True)
    p = result.observed_label.eq(1)
    u = result.observed_label.eq(0)
    included = result[[f"head{i}_included" for i in range(3)]].sum(axis=1)
    if not (included[p] == 3).all() or not (included[u] == 2).all():
        raise AssertionError("two-of-three assignment invariant failed")
    return result


def clone_and_train_heads(
    base_classifier: torch.nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    assignment: pd.DataFrame,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    batch_size: int,
) -> tuple[list[torch.nn.Module], list[dict]]:
    if features.ndim != 2 or len(features) != len(assignment):
        raise ValueError("feature/assignment size mismatch")
    heads, summaries = [], []
    for head_id in range(3):
        torch.manual_seed(int(seed) + head_id)
        torch.cuda.manual_seed_all(int(seed) + head_id)
        head = copy.deepcopy(base_classifier).to(device)
        for parameter in head.parameters():
            parameter.requires_grad = True
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
        )
        selected = np.flatnonzero(
            assignment[f"head{head_id}_included"].to_numpy(dtype=bool)
        )
        generator = torch.Generator().manual_seed(int(seed) + head_id)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(features[selected], labels[selected]),
            batch_size=min(int(batch_size), max(1, len(selected))),
            shuffle=True,
            generator=generator,
        )
        history = []
        head.train()
        for epoch in range(1, int(epochs) + 1):
            total, count = 0.0, 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(head(x), y)
                loss.backward()
                optimizer.step()
                total += float(loss.detach().cpu()) * len(y)
                count += len(y)
            history.append({"epoch": epoch, "train_loss": total / max(count, 1)})
        heads.append(head.eval())
        summaries.append({
            "head": head_id,
            "train_count": int(len(selected)),
            "positive_count": int(labels[selected].eq(1).sum()),
            "unlabeled_count": int(labels[selected].eq(0).sum()),
            "seed": int(seed) + head_id,
            "epochs": int(epochs),
            "history": history,
            "heldout_labels_used": False,
            "backbone_updated": False,
        })
    return heads, summaries


@torch.no_grad()
def predict_heads(
    heads: list[torch.nn.Module], features: torch.Tensor, device: torch.device
) -> np.ndarray:
    if len(heads) != 3:
        raise ValueError("exactly three lightweight heads are required")
    scores = []
    for head in heads:
        head.eval()
        scores.append(torch.sigmoid(head(features.to(device))).cpu().numpy())
    result = np.stack(scores, axis=1)
    if result.shape != (len(features), 3) or not np.isfinite(result).all():
        raise RuntimeError("invalid multihead predictions")
    return result


