"""Expose first/second layers; use the original XOR layer implementations verbatim."""
from dataclasses import dataclass
import torch
from . import bootstrap
from xa_encoder import XorAttentionEncoder, SparseAttentionNeighborhood
from global_xor_sgcn_v15 import NODE_TOTAL
from observation_v15 import MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT

PROVIDERS = MCS_NODE_COUNT + FCS_NODE_COUNT


@dataclass
class Encoded:
    current: torch.Tensor
    first_b: torch.Tensor
    first_u: torch.Tensor
    second_b: torch.Tensor
    second_u: torch.Tensor
    positions: torch.Tensor
    provider_ev: torch.Tensor
    ev_ev: torch.Tensor


class StageEncoder(XorAttentionEncoder):
    def stages(self, states):
        if states.ndim == 1:
            states = states.unsqueeze(0)
        shared = self._all_graphs_equal(states)
        source = states[:1] if shared else states
        _, mcs, fcs, ev, packed = self.unpack(source)
        initial = torch.cat((self.mcs_encoder(mcs), self.fcs_encoder(fcs),
                             self.ev_encoder(ev)), 1)
        decoded = self.decode_edges(packed)
        merged = self.merge_signed_edges(decoded)
        positive = SparseAttentionNeighborhood.from_edges(merged['positive'], len(source), NODE_TOTAL)
        negative = SparseAttentionNeighborhood.from_edges(merged['negative'], len(source), NODE_TOTAL)
        first_b, first_u = self.layers[0](initial, None, positive, negative)
        second_b, second_u = self.layers[1](first_b, first_u, positive, negative)
        # Only small boolean adjacency maps are materialized. No path triples,
        # simulator calls, dataset reads or repeated observation construction.
        provider_ev = torch.zeros((len(source), PROVIDERS, EV_NODE_COUNT),
                                  dtype=torch.bool, device=states.device)
        for relation, offset in (('mcs_from_ev', 0), ('fcs_from_ev', MCS_NODE_COUNT)):
            batch, target, origin = decoded[relation]
            provider_ev[batch, target + offset, origin] = True
        ev_ev = torch.zeros((len(source), EV_NODE_COUNT, EV_NODE_COUNT),
                           dtype=torch.bool, device=states.device)
        batch, target, origin = decoded['ev_from_ev']
        ev_ev[batch, target, origin] = True
        # Candidate itself belongs to its own region. Inactive EVs still cannot
        # enter demand sets, which are intersected with own provider-EV edges.
        diagonal = torch.arange(EV_NODE_COUNT, device=states.device)
        ev_ev[:, diagonal, diagonal] = True
        positions = torch.cat((mcs[..., :2], fcs[..., :2], ev[..., :2]), 1)

        def expand(value):
            return value.expand((len(states),) + value.shape[1:]) if shared else value

        return Encoded(states[:, 0].long(), *(expand(value) for value in
            (first_b, first_u, second_b, second_u, positions, provider_ev, ev_ev)))
