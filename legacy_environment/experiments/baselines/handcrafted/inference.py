"""Actor-only greedy policy using the existing reward-free physical engine."""
from . import bootstrap
import torch
from experiments.baselines.nodeonly.inference import (
    InferenceAgent as BaseAgent, InferenceEngine as BaseEngine)
from .features import SCHEMA
from .model import Actor, Agent
from .observation import HandcraftedObservationBuilder


class InferenceAgent(BaseAgent):
    @classmethod
    def load(cls, path, device):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['version'] != Agent.VERSION or saved['raw_features'] != SCHEMA:
            raise ValueError('Wrong handcrafted checkpoint version or features')
        actor = Actor().to(device)
        actor.load_state_dict(saved['actor']); actor.eval()
        return cls(actor, device), saved['metadata']


class InferenceEngine(BaseEngine):
    def __init__(self, seed, horizon):
        super().__init__(seed, horizon)
        self.world.obs_builder = HandcraftedObservationBuilder(self.world)
