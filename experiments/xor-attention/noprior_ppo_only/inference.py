"""Actor-only inference with the same zero-count observations as training."""
import torch
from .runtime import Agent, SCHEMA, ObservationBuilder, activated
from xa_model import Actor
from experiments.baselines.nodeonly.inference import (
    InferenceAgent as SharedPolicy, InferenceEngine as SharedEngine)


class InferenceAgent(SharedPolicy):
    @classmethod
    def load(cls, path, device='cpu'):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if (payload['version'] != Agent.VERSION or payload['raw_features'] != SCHEMA
                or payload['model'] != 'xor_attention'):
            raise ValueError('Wrong zero-count PPO-only XOR-Attention checkpoint')
        cfg = payload['metadata']['config']
        if (cfg['auxiliary_objective'] != 'none' or cfg['success_coef'] != 0
                or cfg['edge_coef'] != 0):
            raise ValueError('Checkpoint is not PPO-only')
        with activated():
            actor = Actor().to(device)
        actor.load_state_dict(payload['actor'], strict=True)
        actor.requires_grad_(False); actor.eval()
        return cls(actor, device), payload['metadata']


class InferenceEngine(SharedEngine):
    def __init__(self, seed, horizon=200):
        super().__init__(seed, horizon)
        self.world.obs_builder = ObservationBuilder(self.world)
