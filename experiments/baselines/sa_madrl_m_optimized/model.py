"""Permutation-equivariant candidate-set dueling Q network."""
from . import bootstrap
import torch
from torch import nn
from .features import INPUT_DIM


class QNetwork(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(INPUT_DIM, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.advantage = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, features, mask):
        mask = mask.bool()
        if features.ndim != 3 or mask.shape != features.shape[:2] or not mask.any(-1).all():
            raise ValueError('Invalid candidate set or legal mask')
        encoded = self.encoder(features)
        weight = mask[..., None].to(encoded.dtype)
        mean = (encoded * weight).sum(1) / weight.sum(1).clamp_min(1.)
        maximum = encoded.masked_fill(~mask[..., None], -torch.inf).max(1).values
        context = torch.cat((mean, maximum), -1)
        value = self.value(context)
        expanded = context[:, None, :].expand(-1, encoded.shape[1], -1)
        advantage = self.advantage(torch.cat((encoded, expanded), -1)).squeeze(-1)
        legal_mean = (advantage * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)
        return value + advantage - legal_mean
