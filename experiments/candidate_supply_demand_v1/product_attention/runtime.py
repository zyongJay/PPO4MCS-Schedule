"""Same new readout/initialization/PPO physics; product route in Actor AND Critic."""
from pathlib import Path
from unittest.mock import patch
from .. import runtime as control
from ..model import Actor as SharedActor
from .routing import replace_second_layer

HERE = Path(__file__).resolve().parent
ROOT = control.ROOT
OUTPUT = control.HERE / 'results/product_attention'
MODEL = 'product_attention_candidate_supply_demand'
VERSION = 'candidate_supply_demand_v1_product_attention_withprior_ppo_only'
ROUTING = 'sgcn_sign_product'
SCHEMA, FEATURE_MASK, FEATURE_MODE = control.SCHEMA, control.FEATURE_MASK, control.FEATURE_MODE
ObservationBuilder, SnapshotBuilder = control.ObservationBuilder, control.SnapshotBuilder
require_enabled_counts = control.require_enabled_counts


class Actor(SharedActor):
    def __init__(self, reference_encoder=None):
        super().__init__(reference_encoder)
        replace_second_layer(self.graph_encoder)


class Agent(control.Agent):
    VERSION = VERSION

    def __init__(self, model=MODEL, device='cpu', actor_lr=3e-4, critic_lr=5e-4):
        if model != MODEL:
            raise ValueError('Wrong product candidate-supply-demand model')
        # Scoped constructor binding: do not modify shared files/classes globally.
        # Actor initialization/heads consume the exact reference RNG sequence.
        with patch.object(control, 'Actor', Actor):
            super().__init__(control.MODEL, device, actor_lr, critic_lr)
        self.model = model
        # Critic optimizer already points at these same Parameter objects.
        # Rebinding the layer preserves identities, shapes and ordering.
        replace_second_layer(self.critic.graph_encoder)
