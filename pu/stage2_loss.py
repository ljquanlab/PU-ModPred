#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2 PU loss functions."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_stage2_pu_loss(
    logits: torch.Tensor,
    soft_targets: torch.Tensor,
    observed_labels: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Compute ordinary BCE or equal-weight observed-P/observed-U group means."""
    if mode == "none":
        return F.binary_cross_entropy_with_logits(logits, soft_targets)
    if mode != "group_mean":
        raise ValueError(f"Unknown stage2_pu_balance_mode: {mode}")

    per_sample = F.binary_cross_entropy_with_logits(logits, soft_targets, reduction="none")
    positive_mask = observed_labels == 1
    unlabeled_mask = observed_labels == 0
    group_losses = []
    if positive_mask.any():
        group_losses.append(per_sample[positive_mask].mean())
    if unlabeled_mask.any():
        group_losses.append(per_sample[unlabeled_mask].mean())
    if not group_losses:
        raise ValueError("observed_labels contains neither observed P nor observed U")
    if len(group_losses) == 1:
        return group_losses[0]
    return 0.5 * group_losses[0] + 0.5 * group_losses[1]
