"""Independent B/U demand and shared-demand-conditioned substitute supply."""
import math
import torch
from torch import nn
from . import bootstrap
from .encoder import StageEncoder, PROVIDERS
from config import (AREA_LON_MIN, AREA_LON_MAX, AREA_LAT_MIN, AREA_LAT_MAX, COMM_RANGE)
from observation_v15 import MCS_NODE_COUNT, EV_NODE_COUNT
from observation_v14 import CANDIDATE_EV_INDEX, CANDIDATE_IS_STAY, CANDIDATE_ENERGY_MARGIN

READOUT_CONFIG = dict(version='candidate_supply_demand_v1',
    own_candidate_layer=2, context_layer=1, channel_width=32, query_input=72,
    attention_width=16, scorer=[266, 64, 32, 1], counts_enabled=True,
    demand='own_active_EV_neighbors_intersect_candidate_EV_neighbors;self_included',
    supply='other_MCS_FCS_connected_to_demand;each_FCS_once;busy_resources_retained',
    evidence='sum_demand_attention_over_shared_current_provider_EV_edges',
    stay='learned_B_U_tokens;current_position_anchor;same_scorer',
    context='all_five_observable_current_context_fields;training_equals_inference',
    empty_sets='zero_summary_zero_cardinality', auxiliary='none',
    no_future=True, no_rollouts=True, no_additional_matching=True)


def distance_ratio(left, right):
    """Broadcast haversine distance/COMM_RANGE from existing normalized positions.

    Topology/masks NEVER use these rounded float32 coordinates: they reuse the
    packed exact simulator edges. Distances are continuous readout features.
    """
    scale = left.new_tensor((AREA_LON_MAX - AREA_LON_MIN, AREA_LAT_MAX - AREA_LAT_MIN))
    center = left.new_tensor(((AREA_LON_MAX + AREA_LON_MIN) / 2,
                              (AREA_LAT_MAX + AREA_LAT_MIN) / 2))
    a, b = (left * scale + center) * (math.pi / 180), (right * scale + center) * (math.pi / 180)
    delta = b - a
    h = (delta[..., 1] / 2).sin().square() + (delta[..., 0] / 2).sin().square() * a[..., 1].cos() * b[..., 1].cos()
    return (2 * 6371 / COMM_RANGE) * h.clamp(0, 1).sqrt().asin()


def masked_weights(scores, mask):
    # Finite minimum avoids NaN in all-empty rows; explicit mask then gives
    # exactly zero outputs AND gradients for empty/masked neighborhoods.
    weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1)
    weights = weights * mask.to(weights.dtype)
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)


def geometry(encoded, candidates):
    batch, count = candidates.shape[:2]
    rows = torch.arange(batch, device=candidates.device)
    own = encoded.current
    indexes = candidates[..., CANDIDATE_EV_INDEX].long()
    safe_indexes = indexes.clamp(0, EV_NODE_COUNT - 1)
    stay = candidates[..., CANDIDATE_IS_STAY] > .5
    present = (indexes >= 0) | stay
    own_ev = encoded.provider_ev[rows, own]
    candidate_region = encoded.ev_ev[rows[:, None], safe_indexes]
    demand = own_ev[:, None] & (candidate_region | stay[..., None]) & present[..., None]
    adjacency = encoded.provider_ev
    if adjacency.stride(0) == 0:
        adjacency = adjacency[:1]
    adjacency = adjacency.to(candidates.dtype)
    shared = torch.matmul(demand.to(candidates.dtype), adjacency.transpose(1, 2))
    supply = shared > 0
    other = torch.arange(PROVIDERS, device=candidates.device)[None] != own[:, None]
    supply = supply & other[:, None]
    own_pos = encoded.positions[rows, own]
    target_pos = encoded.positions[rows[:, None], safe_indexes + PROVIDERS]
    anchor = torch.where(stay[..., None], own_pos[:, None], target_pos)
    # One vectorized haversine pass supplies all three required distance maps.
    # It replaces three repeated coordinate transforms/trigonometric kernels,
    # not the simulator topology or the definition of any distance feature.
    all_anchors = torch.cat((anchor, own_pos[:, None]), 1)
    distances = distance_ratio(all_anchors[:, :, None], encoded.positions[:, None])
    anchor_ev = distances[:, :count, PROVIDERS:]
    own_ev_distance = distances[:, count, PROVIDERS:]
    demand_relation = torch.stack((own_ev_distance[:, None].expand(-1, count, -1), anchor_ev), -1)
    anchor_supply = distances[:, :count, :PROVIDERS]
    cardinality = torch.stack((demand.sum(-1).to(candidates.dtype).log1p() / math.log1p(EV_NODE_COUNT),
        supply.sum(-1).to(candidates.dtype).log1p() / math.log1p(PROVIDERS - 1)), -1)
    return dict(demand_mask=demand, supply_mask=supply, adjacency=adjacency,
                demand_relation=demand_relation, supply_distance=anchor_supply,
                counts=cardinality, indexes=safe_indexes, stay=stay, present=present)


class ChannelReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 16))
        self.demand_key = nn.Linear(32, 16, bias=False)
        self.demand_value = nn.Linear(32, 32, bias=False)
        self.supply_key = nn.Linear(32, 16, bias=False)
        self.supply_value = nn.Linear(32, 32, bias=False)
        self.demand_bias = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        self.supply_bias = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, query_input, states, geo):
        query = self.query(query_input)
        # Several acting MCSs share this same graph. Their queries/masks differ,
        # but graph keys/values do not; compute those once and broadcast them.
        if states.stride(0) == 0:
            states = states[:1]
        ev, providers = states[:, PROVIDERS:], states[:, :PROVIDERS]
        demand_scores = torch.matmul(query, self.demand_key(ev).transpose(1, 2)) / 4
        demand_scores = demand_scores + self.demand_bias(geo['demand_relation']).squeeze(-1)
        alpha = masked_weights(demand_scores, geo['demand_mask'])
        demand = torch.matmul(alpha, self.demand_value(ev))
        evidence = torch.matmul(alpha, geo['adjacency'].transpose(1, 2))
        supply_relation = torch.stack((evidence, geo['supply_distance']), -1)
        supply_scores = torch.matmul(query, self.supply_key(providers).transpose(1, 2)) / 4
        supply_scores = supply_scores + self.supply_bias(supply_relation).squeeze(-1)
        beta = masked_weights(supply_scores, geo['supply_mask'])
        supply = torch.matmul(beta, self.supply_value(providers))
        return demand, supply


class Actor(nn.Module):
    def __init__(self, reference_encoder=None):
        super().__init__()
        if reference_encoder is None:
            self.graph_encoder = StageEncoder()
        else:
            # Keep the historical graph initialization and RNG sequence. Only
            # the readout is new, not the graph/Critic starting weights.
            with torch.random.fork_rng(devices=[]):
                self.graph_encoder = StageEncoder()
            self.graph_encoder.load_state_dict(reference_encoder.state_dict(), strict=True)
        self.stay_tokens = nn.Parameter(torch.empty(2, 32))
        nn.init.normal_(self.stay_tokens, std=.02)
        self.channels = nn.ModuleList((ChannelReadout(), ChannelReadout()))
        self.scorer = nn.Sequential(nn.Linear(266, 64), nn.SiLU(), nn.Linear(64, 32),
                                    nn.SiLU(), nn.Linear(32, 1))

    def forward(self, states, candidates, context):
        if context.shape != (len(states), 5):
            raise ValueError('Require all five current observable context fields')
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
            own_channels.append(own); target_channels.append(target)
            demand_channels.append(demand); supply_channels.append(supply)
        features = torch.cat((*own_channels, *target_channels, *demand_channels, *supply_channels,
                              relation, expanded_context, geo['counts']), -1)
        logits = self.scorer(features).squeeze(-1)
        # The common PPO interface has a second return value; no auxiliary head
        # or labels are computed. This tensor is never used in PPO-only loss.
        return logits, torch.zeros_like(logits)
