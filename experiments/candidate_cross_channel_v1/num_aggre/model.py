"""Same 330d cross-channel readout: own/candidate at K, context pooling at 1."""
from copy import deepcopy
import torch

from experiments.candidate_cross_channel_v1.model import Actor as NativeActor, READOUT_CONFIG
from experiments.candidate_supply_demand_v1.model import (
    geometry, PROVIDERS, CANDIDATE_IS_STAY, CANDIDATE_ENERGY_MARGIN,
)
from .encoder import StageEncoder, require_depth

READOUT_VERSION = 'candidate_cross_channel_num_aggre_v1'


def readout_config(num_aggre):
    require_depth(num_aggre)
    result = deepcopy(READOUT_CONFIG)
    result.update(version=READOUT_VERSION, own_candidate_layer=num_aggre, context_layer=1)
    result['interactions']['layer'] = num_aggre
    return result


class Actor(NativeActor):
    def __init__(self, reference_encoder=None, num_aggre=2):
        require_depth(num_aggre)
        super().__init__(reference_encoder)
        self.graph_encoder = StageEncoder.from_reference(self.graph_encoder, num_aggre, 'actor')

    def readout_features(self, states, candidates, context):
        if context.shape != (len(states), 5):
            raise ValueError('Require all five current observable context fields')
        encoded = self.graph_encoder.stages(states)
        geo = geometry(encoded, candidates)
        rows = torch.arange(len(states), device=states.device)
        relation = candidates[..., CANDIDATE_IS_STAY:CANDIDATE_ENERGY_MARGIN + 1]
        expanded_context = context[:, None].expand(-1, candidates.shape[1], -1)
        own_channels, target_channels, demand_channels, supply_channels = [], [], [], []
        for index, (first, final) in enumerate(((encoded.first_b, encoded.final_b),
                                              (encoded.first_u, encoded.final_u))):
            own = final[rows, encoded.current][:, None].expand(-1, candidates.shape[1], -1)
            target = final[rows[:, None], geo['indexes'] + PROVIDERS]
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
