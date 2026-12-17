"""Shared per-candidate scalar Q; plain target max, no dueling/Double/aux."""
from . import bootstrap
import torch
from torch import nn
from .features import INPUT_DIM


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(INPUT_DIM, 20), nn.ReLU(), nn.Linear(20, 20),
                                    nn.ReLU(), nn.Linear(20, 1))

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def masked_max(q, masks):
    if not masks.any(-1).all():
        raise ValueError('No legal bootstrap action')
    return q.masked_fill(~masks, -torch.inf).max(-1).values
