"""Product checkpoint loader; identical complete-context inference/physical engine."""
import torch
from . import runtime
from ..inference import InferenceAgent as SharedPolicy, InferenceEngine, current_context


class InferenceAgent(SharedPolicy):
    @classmethod
    def load(cls, path, device='cpu'):
        runtime.require_enabled_counts()
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if (saved['version'] != runtime.VERSION or saved['model'] != runtime.MODEL
                or saved['raw_features'] != runtime.SCHEMA):
            raise ValueError('Wrong product candidate-supply-demand checkpoint')
        cfg = saved['metadata']['config']
        if (cfg['routing_rule'] != runtime.ROUTING or cfg['readout_version'] != 'candidate_supply_demand_v1'
                or cfg['raw_feature_mask'] != 'none' or cfg['auxiliary_objective'] != 'none'
                or cfg['success_coef'] != 0 or cfg['edge_coef'] != 0):
            raise ValueError('Product experiment configuration mismatch')
        actor = runtime.Actor().to(device)
        actor.load_state_dict(saved['actor'], strict=True)
        actor.requires_grad_(False); actor.eval()
        return cls(actor, device), saved['metadata']
