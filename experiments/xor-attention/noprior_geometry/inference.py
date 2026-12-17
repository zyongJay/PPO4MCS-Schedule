"""Independent masked observations and Actor-only checkpoint inference."""
from .runtime import Agent, Actor, ObservationBuilder, SCHEMA, activated
import torch
from experiments.baselines.nodeonly.inference import (
    InferenceAgent as SharedPolicy, InferenceEngine as SharedEngine)


class InferenceAgent(SharedPolicy):
    @classmethod
    def load(cls, path, device='cpu'):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if (payload['version'] != Agent.VERSION or payload['raw_features'] != SCHEMA
                or payload['model'] != 'xor_attention'):
            raise ValueError('Wrong XOR-Attention zero-count geometry checkpoint')
        with activated():
            actor = Actor().to(device)
        actor.load_state_dict(payload['actor'], strict=True)
        actor.requires_grad_(False); actor.eval()
        return cls(actor, device), payload['metadata']


class InferenceEngine(SharedEngine):
    def __init__(self, seed, horizon=200):
        super().__init__(seed, horizon)
        self.world.obs_builder = ObservationBuilder(self.world)
