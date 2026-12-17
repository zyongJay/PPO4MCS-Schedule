"""Actor-only greedy policy using the existing reward-free physical engine."""
from . import bootstrap
import torch
from experiments.baselines.nodeonly.inference import (
    InferenceAgent as BaseAgent, InferenceEngine as BaseEngine)
from .policy.observation import SCHEMA, Observation
from .policy.model import Actor, Agent



class InferenceAgent(BaseAgent):
    @classmethod
    def load(cls, path, device):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['version'] != Agent.VERSION or saved['raw_features'] != SCHEMA:
            raise ValueError('Wrong forecast MAPPO checkpoint version or features')
        actor = Actor().to(device)
        actor.load_state_dict(saved['actor']); actor.eval()
        return cls(actor, device), saved['metadata']


class InferenceEngine(BaseEngine):
    def __init__(self, seed, horizon, forecaster):
        super().__init__(seed, horizon)
        self.world.obs_builder = Observation(self.world, forecaster)

    def execute(self, prepared):
        done = super().execute(prepared)
        self.world.obs_builder.forecast.advance(self.world)
        return done
