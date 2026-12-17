"""Native XOR-Attention kernels with independently parameterized depth 1..4."""
from dataclasses import dataclass
import hashlib

import torch
from torch import nn

from experiments.candidate_supply_demand_v1.encoder import (
    StageEncoder as NativeEncoder, SparseAttentionNeighborhood, NODE_TOTAL,
    MCS_NODE_COUNT, EV_NODE_COUNT, PROVIDERS,
)
from xa_encoder import XorAttentionLayer


def require_depth(value):
    if type(value) is not int or value not in (1, 2, 3, 4):
        raise ValueError('num_aggre must be an integer in 1,2,3,4')


@dataclass
class Encoded:
    current: torch.Tensor
    first_b: torch.Tensor
    first_u: torch.Tensor
    final_b: torch.Tensor
    final_u: torch.Tensor
    positions: torch.Tensor
    provider_ev: torch.Tensor
    ev_ev: torch.Tensor


class StageEncoder(NativeEncoder):
    @classmethod
    def from_reference(cls, reference, num_aggre, role):
        """Keep every common weight and the caller's RNG; seed extra layers locally."""
        require_depth(num_aggre)
        material = torch.get_rng_state().numpy().tobytes()
        with torch.random.fork_rng(devices=[]):
            result = cls()
            result.load_state_dict(reference.state_dict(), strict=True)
            layers = list(result.layers[:num_aggre])
            for index in range(2, num_aggre):
                seed = int.from_bytes(hashlib.sha256(
                    material + f'num_aggre_v1:{role}:{index}'.encode()).digest()[:8], 'little')
                torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
                layers.append(XorAttentionLayer(32, first_layer=False))
            result.layers = nn.ModuleList(layers)
        result.layers_count = num_aggre
        return result.to(next(reference.parameters()).device)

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
        final_b, final_u = first_b, first_u
        for layer in self.layers[1:]:
            final_b, final_u = layer(final_b, final_u, positive, negative)
        provider_ev = torch.zeros((len(source), PROVIDERS, EV_NODE_COUNT),
                                  dtype=torch.bool, device=states.device)
        for relation, offset in (('mcs_from_ev', 0), ('fcs_from_ev', MCS_NODE_COUNT)):
            batch, target, origin = decoded[relation]
            provider_ev[batch, target + offset, origin] = True
        ev_ev = torch.zeros((len(source), EV_NODE_COUNT, EV_NODE_COUNT),
                           dtype=torch.bool, device=states.device)
        batch, target, origin = decoded['ev_from_ev']
        ev_ev[batch, target, origin] = True
        diagonal = torch.arange(EV_NODE_COUNT, device=states.device)
        ev_ev[:, diagonal, diagonal] = True
        positions = torch.cat((mcs[..., :2], fcs[..., :2], ev[..., :2]), 1)

        def expand(value):
            return value.expand((len(states),) + value.shape[1:]) if shared else value

        return Encoded(states[:, 0].long(), *(expand(value) for value in
            (first_b, first_u, final_b, final_u, positions, provider_ev, ev_ev)))
