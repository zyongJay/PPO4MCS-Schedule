"""Task-space auxiliary objectives for v15-xorsgcn (no topology labels).

Targets are detached empirical, discounted success credits, not edge signs.
Explicit ranking evidence is required; unchosen actions are NOT negatives.
An optional normalizer supports exact logical-minibatch gradient accumulation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class XorLossConfig:
    success_weight: float = 0.1
    rank_weight: float = 0.0
    success_gamma: float = 0.99
    rank_margin: float = 0.2
    temperature: float = 0.5
    success_distance_scale: float = 2.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('loss hyperparameters must be finite')
        if min(self.success_weight, self.rank_weight, self.rank_margin) < 0:
            raise ValueError('loss weights and margin must be nonnegative')
        if not 0 < self.success_gamma <= 1:
            raise ValueError('success_gamma must be in (0, 1]')
        if self.temperature <= 0 or self.success_distance_scale <= 0:
            raise ValueError('temperature and distance scale must be positive')


def _weighted_mean(values, weights, reference, normalizer):
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('sample weights must be finite and nonnegative')
    total = weights.sum() if normalizer is None else reference.new_tensor(normalizer)
    if not torch.isfinite(total) or total < 0:
        raise ValueError('normalizer must be finite and nonnegative')
    if total == 0:
        if weights.sum() > 0:
            raise ValueError('positive weights with zero normalizer')
        return reference.sum() * 0.0
    return (values * weights).sum() / total


def success_loss(logits, targets, mask=None, weights=None, *, normalizer=None):
    """Weighted Brier loss: mean((sigmoid(b-alpha*D)-Y)^2).

    Only observed outcomes are supervised. Soft discounted targets are valid;
    masked unknown targets can be NaN and are removed before evaluation.
    """
    if logits.shape != targets.shape:
        raise ValueError('success logits and targets must have equal shapes')
    valid = torch.ones_like(logits, dtype=torch.bool) if mask is None else mask.bool()
    if valid.shape != logits.shape or (weights is not None and weights.shape != logits.shape):
        raise ValueError('success masks/weights must match logits')
    y = targets.detach()[valid]
    if not torch.isfinite(y).all() or ((y < 0) | (y > 1)).any():
        raise ValueError('observed success targets must be finite in [0, 1]')
    w = torch.ones_like(y) if weights is None else weights.detach()[valid]
    return _weighted_mean((logits[valid].sigmoid() - y).square(), w, logits, normalizer)


def rank_loss(distances, pairs, *, margin=0.2, weights=None,
              legal_mask=None, normalizer=None):
    """Hinge ranking from reliable (row, better_action, worse_action) labels.

    Minimize relu(margin + D_better - D_worse). No mining from edge type,
    unselected actions, or a different state's observed outcome is performed.
    """
    if distances.ndim != 2 or margin < 0 or not math.isfinite(margin):
        raise ValueError('rank distances must be [B,K] and margin nonnegative')
    if pairs.ndim != 2 or pairs.shape[1] != 3 or pairs.dtype != torch.long:
        raise ValueError('rank pairs must be an int64 [N,3] tensor')
    row, better, worse = pairs.unbind(-1)
    if ((row < 0) | (row >= distances.shape[0])).any() or \
            ((better < 0) | (better >= distances.shape[1])).any() or \
            ((worse < 0) | (worse >= distances.shape[1])).any() or (better == worse).any():
        raise ValueError('rank pair index out of range or identical candidates')
    if legal_mask is not None:
        if legal_mask.shape != distances.shape or not (
                legal_mask[row, better].bool() & legal_mask[row, worse].bool()).all():
            raise ValueError('rank pairs must reference legal candidates')
    values = F.relu(float(margin) + distances[row, better] - distances[row, worse])
    w = torch.ones_like(values) if weights is None else weights.detach()
    if w.shape != values.shape:
        raise ValueError('rank weights must have one value per pair')
    return _weighted_mean(values, w, distances, normalizer)


class XorSGCNLoss(nn.Module):
    """Auxiliary part of Actor loss; Critic and PPO objectives stay separate."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or XorLossConfig()

    def forward(self, selected_logits, targets, mask, distances, *,
                success_weights=None, pairs=None, rank_weights=None,
                legal_mask=None, success_normalizer=None, rank_normalizer=None):
        ls = success_loss(selected_logits, targets, mask, success_weights,
                          normalizer=success_normalizer)
        lr = distances.sum() * 0.0
        if self.config.rank_weight > 0:
            if pairs is None:
                raise ValueError('Lrank requires explicit reliable ranking evidence')
            lr = rank_loss(distances, pairs, margin=self.config.rank_margin,
                           weights=rank_weights, legal_mask=legal_mask,
                           normalizer=rank_normalizer)
        total = self.config.success_weight * ls + self.config.rank_weight * lr
        return total, {'low_success_loss': ls.detach(), 'low_rank_loss': lr.detach(),
                       'low_auxiliary_loss': total.detach()}
