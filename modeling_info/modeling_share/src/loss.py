"""Shared Focal + Hard-Negative (FocalHN) loss functions for SnapGuard models.

Implements:
- FocalHNLoss: Binary Focal Loss with extra penalty on Hard-Negative frames
  (is_hard_negative == 1 and target == 0), avoiding large pos_weight.
- MultiTaskFocalHNLoss: Dual-head wrapper for primary `is_jumpscare_event`
  and auxiliary `is_jumpscare_onset` targets.
- build_lgbm_sample_weights: Sample weight helper for GBDT models.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalHNLoss(nn.Module):
    """Binary Focal Loss with Hard-Negative weighting (no large pos_weight).

    Args:
        alpha: Focal balancing weight for positive class (default 0.25).
        gamma: Focusing parameter >= 0 (default 2.0).
        hn_weight: Multiplier applied to negative frames marked as hard negatives
            (`is_hard_negative > 0` and `target < 0.5`). Must be >= 1.0.
        reduction: 'mean', 'sum', or 'none'.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        hn_weight: float = 3.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if hn_weight < 1.0:
            raise ValueError(f"hn_weight must be >= 1.0, got {hn_weight}")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Invalid reduction '{reduction}'")

        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.hn_weight = float(hn_weight)
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        is_hard_negative: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        targets = targets.to(dtype=logits.dtype, device=logits.device)
        if targets.shape != logits.shape:
            targets = targets.view_as(logits)

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * (1.0 - p_t).pow(self.gamma)
        loss = focal_weight * bce

        if is_hard_negative is not None and self.hn_weight > 1.0:
            hn = is_hard_negative.to(dtype=logits.dtype, device=logits.device)
            if hn.shape != logits.shape:
                hn = hn.view_as(logits)
            neg_mask = (targets < 0.5).to(dtype=logits.dtype)
            hn_mult = 1.0 + (self.hn_weight - 1.0) * (hn > 0.5).to(dtype=logits.dtype) * neg_mask
            loss = loss * hn_mult

        if mask is not None:
            m = mask.to(dtype=logits.dtype, device=logits.device)
            if m.shape != logits.shape:
                m = m.view_as(logits)
            loss = loss * m
            if self.reduction == "mean":
                denom = m.sum().clamp_min(1.0)
                return loss.sum() / denom
            if self.reduction == "sum":
                return loss.sum()
            return loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class MultiTaskFocalHNLoss(nn.Module):
    """Multi-task FocalHN loss for primary `is_jumpscare_event` + aux `is_jumpscare_onset`."""

    def __init__(
        self,
        event_alpha: float = 0.25,
        event_gamma: float = 2.0,
        event_hn_weight: float = 3.0,
        onset_alpha: float = 0.25,
        onset_gamma: float = 2.0,
        onset_hn_weight: float = 3.0,
        onset_loss_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.event_loss_fn = FocalHNLoss(
            alpha=event_alpha,
            gamma=event_gamma,
            hn_weight=event_hn_weight,
            reduction="mean",
        )
        self.onset_loss_fn = FocalHNLoss(
            alpha=onset_alpha,
            gamma=onset_gamma,
            hn_weight=onset_hn_weight,
            reduction="mean",
        )
        self.onset_loss_weight = float(onset_loss_weight)

    def forward(
        self,
        event_logits: torch.Tensor,
        event_targets: torch.Tensor,
        onset_logits: Optional[torch.Tensor] = None,
        onset_targets: Optional[torch.Tensor] = None,
        is_hard_negative: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        ev_loss = self.event_loss_fn(
            event_logits,
            event_targets,
            is_hard_negative=is_hard_negative,
            mask=mask,
        )
        if onset_logits is not None and onset_targets is not None and self.onset_loss_weight > 0.0:
            on_loss = self.onset_loss_fn(
                onset_logits,
                onset_targets,
                is_hard_negative=is_hard_negative,
                mask=mask,
            )
            total = ev_loss + self.onset_loss_weight * on_loss
            comps = {
                "total_loss": float(total.detach().item()),
                "event_loss": float(ev_loss.detach().item()),
                "onset_loss": float(on_loss.detach().item()),
            }
        else:
            total = ev_loss
            comps = {
                "total_loss": float(total.detach().item()),
                "event_loss": float(ev_loss.detach().item()),
                "onset_loss": 0.0,
            }

        if return_components:
            return total, comps
        return total


def build_lgbm_sample_weights(
    y: np.ndarray,
    is_hard_negative: Optional[np.ndarray] = None,
    hn_weight: float = 3.0,
    pos_weight: float = 1.0,
) -> np.ndarray:
    """Build per-frame sample weights for GBDT training with Hard-Negative emphasis."""
    y_arr = np.asarray(y, dtype=np.float64)
    weights = np.ones_like(y_arr, dtype=np.float64)
    if pos_weight != 1.0:
        weights[y_arr >= 0.5] = float(pos_weight)
    if is_hard_negative is not None and hn_weight > 1.0:
        hn_arr = np.asarray(is_hard_negative, dtype=np.int8)
        hn_neg_mask = (hn_arr > 0) & (y_arr < 0.5)
        weights[hn_neg_mask] *= float(hn_weight)
    return weights
