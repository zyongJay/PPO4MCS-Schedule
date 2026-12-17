"""Independent checkpoint boundary; unchanged Critic and XOR graph encoders."""
from pathlib import Path
from unittest.mock import patch

from experiments.candidate_supply_demand_v1 import runtime as control
from .model import Actor, READOUT_CONFIG

HERE = Path(__file__).resolve().parent
ROOT = control.ROOT
OUTPUT = HERE / 'results/xor_attention'
MODEL = 'xor_attention_candidate_cross_channel'
VERSION = 'candidate_cross_channel_v1_withprior_ppo_only'
SCHEMA, FEATURE_MASK, FEATURE_MODE = control.SCHEMA, control.FEATURE_MASK, control.FEATURE_MODE
ObservationBuilder, SnapshotBuilder = control.ObservationBuilder, control.SnapshotBuilder
require_enabled_counts = control.require_enabled_counts


def require_config(cfg):
    expected = dict(model=MODEL, readout_version=READOUT_CONFIG['version'],
                    raw_feature_mask=FEATURE_MASK, feature_mask_version=FEATURE_MODE,
                    auxiliary_objective='none', success_coef=0., edge_coef=0.)
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise ValueError('Wrong cross-channel readout/PPO-only/raw feature configuration')


class Agent(control.Agent):
    VERSION = VERSION

    def __init__(self, model=MODEL, device='cpu', actor_lr=3e-4, critic_lr=5e-4):
        if model != MODEL:
            raise ValueError('Wrong cross-channel model identity')
        # Same reference Critic/graph initialization, new Actor only. Scoped
        # binding leaves every historical module/class unchanged afterwards.
        with patch.object(control, 'Actor', Actor):
            super().__init__(control.MODEL, device, actor_lr, critic_lr)
        self.model = model

    @classmethod
    def load(cls, path, device='cpu', *, optimizers=False):
        agent, metadata = super().load(path, device, optimizers=optimizers)
        require_config(metadata['config'])
        return agent, metadata
