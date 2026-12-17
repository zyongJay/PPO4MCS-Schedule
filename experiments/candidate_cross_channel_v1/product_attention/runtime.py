"""Route-only control: same initialized cross-channel Actor/Critic parameters."""
from pathlib import Path
from unittest.mock import patch

from .. import runtime as control
from ..model import Actor as CrossChannelActor
from experiments.candidate_supply_demand_v1.product_attention import routing

HERE = Path(__file__).resolve().parent
ROOT = control.ROOT
OUTPUT = control.HERE / 'results/product_attention'
MODEL = 'product_attention_candidate_cross_channel'
VERSION = 'candidate_cross_channel_v1_product_attention_withprior_ppo_only'
ROUTING = 'sgcn_sign_product'
SCHEMA, FEATURE_MASK, FEATURE_MODE = control.SCHEMA, control.FEATURE_MASK, control.FEATURE_MODE
ObservationBuilder, SnapshotBuilder = control.ObservationBuilder, control.SnapshotBuilder
require_enabled_counts = control.require_enabled_counts


def require_config(cfg):
    # Validate the exact same decoder/features/PPO settings, changing identity
    # only for this check. The persisted product identity remains distinct.
    control.require_config({**cfg, 'model': control.MODEL})
    if cfg.get('model') != MODEL or cfg.get('routing_rule') != ROUTING:
        raise ValueError('Require product routing in Actor AND Critic')


class Actor(CrossChannelActor):
    def __init__(self, reference_encoder=None):
        super().__init__(reference_encoder)
        routing.replace_second_layer(self.graph_encoder)


class Agent(control.control.Agent):
    VERSION = VERSION

    def __init__(self, model=MODEL, device='cpu', actor_lr=3e-4, critic_lr=5e-4):
        if model != MODEL:
            raise ValueError('Wrong cross-channel product model identity')
        # Reuse the common constructor directly, rather than the XOR-specific
        # checkpoint validator. This builds the SAME cross-channel modules and
        # optimizer parameter references as the completed XOR control.
        with patch.object(control.control, 'Actor', Actor):
            super().__init__(control.control.MODEL, device, actor_lr, critic_lr)
        self.model = model
        routing.replace_second_layer(self.critic.graph_encoder)

    @classmethod
    def load(cls, path, device='cpu', *, optimizers=False):
        agent, metadata = super().load(path, device, optimizers=optimizers)
        require_config(metadata['config'])
        return agent, metadata
