"""Depth-aware checkpoint and optimizer boundary; original runtime stays intact."""
from functools import partial
from pathlib import Path
from unittest.mock import patch
import torch

from experiments.candidate_cross_channel_v1 import runtime as native
from .encoder import StageEncoder, require_depth
from .model import Actor, READOUT_VERSION

HERE = Path(__file__).resolve().parent
ROOT = native.ROOT
OUTPUT = ROOT / 'extended_results/num_aggre_comp'
MODEL = native.MODEL
VERSION = 'candidate_cross_channel_num_aggre_v1_withprior_ppo_only'
SCHEMA = native.SCHEMA
ObservationBuilder, SnapshotBuilder = native.ObservationBuilder, native.SnapshotBuilder
require_enabled_counts = native.require_enabled_counts


def require_config(cfg):
    require_depth(cfg.get('num_aggre'))
    if cfg.get('readout_version') != READOUT_VERSION:
        raise ValueError('Wrong configurable-depth readout')
    native.require_config(dict(cfg, readout_version='candidate_cross_channel_v1'))


def read_checkpoint(path):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if (payload['version'] != VERSION or payload['model'] != MODEL
            or payload['raw_features'] != SCHEMA):
        raise ValueError('Wrong depth checkpoint/version/features')
    require_config(payload['metadata']['config'])
    return payload


class Agent(native.Agent):
    VERSION = VERSION

    def __init__(self, model=MODEL, device='cpu', actor_lr=3e-4, critic_lr=5e-4, num_aggre=2):
        require_depth(num_aggre)
        with patch.object(native, 'Actor', partial(Actor, num_aggre=num_aggre)):
            super().__init__(model, device, actor_lr, critic_lr)
        self.num_aggre = num_aggre
        self.critic.graph_encoder = StageEncoder.from_reference(
            self.critic.graph_encoder, num_aggre, 'critic')
        # Include added layers and exclude removed ones in both optimizers.
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

    def save(self, path, metadata):
        require_config(metadata['config'])
        if metadata['config']['num_aggre'] != self.num_aggre:
            raise ValueError('Checkpoint configuration/encoder depth mismatch')
        return super().save(path, metadata)

    @classmethod
    def load(cls, path, device='cpu', *, optimizers=False):
        payload = read_checkpoint(path)
        cfg = payload['metadata']['config']
        result = cls(payload['model'], device, cfg['actor_lr'], cfg['critic_lr'],
                     num_aggre=cfg['num_aggre'])
        result.actor.load_state_dict(payload['actor'], strict=True)
        result.critic.load_state_dict(payload['critic'], strict=True)
        if optimizers:
            result.actor_optimizer.load_state_dict(payload['actor_optimizer'])
            result.critic_optimizer.load_state_dict(payload['critic_optimizer'])
        return result, payload['metadata']
