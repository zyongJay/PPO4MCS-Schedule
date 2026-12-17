"""Explicit MCS-B/EV-U and MCS-U/EV-B interactions in the Actor readout."""
from copy import deepcopy
import hashlib

import torch
from torch import nn

from experiments.candidate_supply_demand_v1.model import (
    Actor as PreviousActor, READOUT_CONFIG as PREVIOUS_READOUT_CONFIG,
    geometry, PROVIDERS, CANDIDATE_IS_STAY, CANDIDATE_ENERGY_MARGIN,
)

READOUT_CONFIG = deepcopy(PREVIOUS_READOUT_CONFIG)
READOUT_CONFIG.update(
    version='candidate_cross_channel_v1', scorer=[330, 64, 32, 1],
    interactions=dict(
        layer=2, demand_pair=['MCS_B', 'EV_U'], supply_pair=['MCS_U', 'EV_B'],
        projection=[32, 32], independent_projections=4,
        operators=['left', 'right', 'elementwise_product', 'absolute_difference'],
        compression=[128, 32], extra_features=64,
        stay='reuse_original_B_U_tokens;no_new_tokens', padding='zero_new_features',
        initialization='preserve_existing_weights_and_RNG;new_modules_and_columns_random',
        semantics='role-aligned inductive bias, not pure physical demand/supply variables',
        supervision='PPO_only;no_distance_objective;no_auxiliary_labels'),
)


class PairInteraction(nn.Module):
    """Learn a common comparison space without imposing metric constraints."""
    def __init__(self):
        super().__init__()
        self.mcs_projection = nn.Sequential(nn.Linear(32, 32), nn.SiLU())
        self.ev_projection = nn.Sequential(nn.Linear(32, 32), nn.SiLU())
        self.compress = nn.Sequential(nn.Linear(128, 32), nn.SiLU())

    def pair_features(self, own, target):
        left, right = self.mcs_projection(own), self.ev_projection(target)
        return torch.cat((left, right, left * right, (left - right).abs()), -1)

    def forward(self, own, target):
        return self.compress(self.pair_features(own, target))


class Actor(PreviousActor):
    def __init__(self, reference_encoder=None):
        # Construct the exact old Actor first: graph, poolers, tokens and old
        # scorer weights retain their seed-matched initialization.
        super().__init__(reference_encoder)
        old_first = self.scorer[0]
        # New parameters must not shift any existing component's RNG stream.
        # A local deterministic stream initializes NONZERO trainable columns,
        # so both interactions can receive PPO gradients from the first update.
        material = torch.get_rng_state().numpy().tobytes() + b'candidate_cross_channel_v1'
        seed = int.from_bytes(hashlib.sha256(material).digest()[:8], 'little')
        generator = torch.Generator(device='cpu').manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(generator.get_state())
            self.demand_interaction = PairInteraction()
            self.supply_interaction = PairInteraction()
            expanded_first = nn.Linear(330, 64)
            with torch.no_grad():
                expanded_first.weight[:, :266].copy_(old_first.weight)
                expanded_first.bias.copy_(old_first.bias)
            self.scorer[0] = expanded_first

    def readout_features(self, states, candidates, context):
        if context.shape != (len(states), 5):
            raise ValueError('Require all five current observable context fields')
        # One graph pass for all candidates; all legacy sets, queries and
        # first-layer demand/supply poolers are unchanged.
        encoded = self.graph_encoder.stages(states)
        geo = geometry(encoded, candidates)
        rows = torch.arange(len(states), device=states.device)
        relation = candidates[..., CANDIDATE_IS_STAY:CANDIDATE_ENERGY_MARGIN + 1]
        expanded_context = context[:, None].expand(-1, candidates.shape[1], -1)
        own_channels, target_channels, demand_channels, supply_channels = [], [], [], []
        for index, (first, second) in enumerate(((encoded.first_b, encoded.second_b),
                                               (encoded.first_u, encoded.second_u))):
            own = second[rows, encoded.current][:, None].expand(-1, candidates.shape[1], -1)
            target = second[rows[:, None], geo['indexes'] + PROVIDERS]
            target = torch.where(geo['stay'][..., None], self.stay_tokens[index], target)
            target = target * geo['present'][..., None]
            query_input = torch.cat((own, target, relation, expanded_context), -1)
            demand, supply = self.channels[index](query_input, first, geo)
            own_channels.append(own)
            target_channels.append(target)
            demand_channels.append(demand)
            supply_channels.append(supply)
        legacy = torch.cat((*own_channels, *target_channels, *demand_channels, *supply_channels,
                            relation, expanded_context, geo['counts']), -1)
        present = geo['present'][..., None]
        demand_pair = self.demand_interaction(own_channels[0], target_channels[1]) * present
        supply_pair = self.supply_interaction(own_channels[1], target_channels[0]) * present
        return torch.cat((legacy, demand_pair, supply_pair), -1)

    def forward(self, states, candidates, context):
        logits = self.scorer(self.readout_features(states, candidates, context)).squeeze(-1)
        # Preserve the common PPO interface without computing auxiliary heads.
        return logits, torch.zeros_like(logits)
