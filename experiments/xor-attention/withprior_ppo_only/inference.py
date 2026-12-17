"""Strict Actor-only inference with native, nonzero-count observations."""
import torch
from .runtime import Agent, SCHEMA, FEATURE_MASK, ObservationBuilder, require_enabled_counts
from xa_model import Actor
from experiments.baselines.nodeonly.inference import (
    InferenceAgent as SharedPolicy, InferenceEngine as SharedEngine)


class InferenceAgent(SharedPolicy):
    @classmethod
    def load(cls, path, device='cpu'):
        require_enabled_counts()
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if (payload['version'] != Agent.VERSION or payload['raw_features'] != SCHEMA
                or payload['model'] != 'xor_attention'):
            raise ValueError('Wrong all-counts-enabled XOR-Attention checkpoint')
        cfg = payload['metadata']['config']
        if (cfg['auxiliary_objective'] != 'none' or cfg['success_coef'] != 0
                or cfg['edge_coef'] != 0 or cfg['raw_feature_mask'] != FEATURE_MASK):
            raise ValueError('Require all-counts-enabled PPO-only configuration')
        actor = Actor().to(device)
        actor.load_state_dict(payload['actor'], strict=True)
        actor.requires_grad_(False); actor.eval()
        return cls(actor, device), payload['metadata']


class InferenceEngine(SharedEngine):
    def __init__(self, seed, horizon=200):
        require_enabled_counts()
        super().__init__(seed, horizon)
        self.world.obs_builder = ObservationBuilder(self.world)
