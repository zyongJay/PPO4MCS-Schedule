"""Actor-only product-route inference with the unchanged native count inputs."""
import torch
from .runtime import Actor, Agent, SCHEMA, MODEL, ROUTING, require_enabled_counts
from experiments.baselines.nodeonly.inference import InferenceAgent as SharedPolicy
from experiments.baselines.nodeonly.inference import InferenceEngine as SharedEngine
from .runtime import ObservationBuilder


class InferenceAgent(SharedPolicy):
    @classmethod
    def load(cls, path, device='cpu'):
        require_enabled_counts()
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if (payload['version'] != Agent.VERSION or payload['model'] != MODEL
                or payload['raw_features'] != SCHEMA):
            raise ValueError('Wrong sign-product Attention checkpoint')
        cfg = payload['metadata']['config']
        if (cfg['routing_rule'] != ROUTING or cfg['raw_feature_mask'] != 'none'
                or cfg['auxiliary_objective'] != 'none' or cfg['success_coef'] != 0 or cfg['edge_coef'] != 0):
            raise ValueError('Invalid sign-product experiment configuration')
        actor = Actor().to(device); actor.load_state_dict(payload['actor'], strict=True)
        actor.requires_grad_(False); actor.eval()
        return cls(actor, device), payload['metadata']


class InferenceEngine(SharedEngine):
    def __init__(self, seed, horizon=200):
        require_enabled_counts()
        super().__init__(seed, horizon)
        self.world.obs_builder = ObservationBuilder(self.world)
