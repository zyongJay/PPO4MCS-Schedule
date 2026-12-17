"""Own/local-observation encoding followed by the v17 MCS hypergraph."""
from __future__ import annotations

import torch
from torch import nn

from global_adaptive_hypergraph_v16 import _mlp
from global_adaptive_hypergraph_v17 import (
    CandidateConditionedHypergraphActor, CandidateConditionedHypergraphCritic,
    CandidateConditionedMCSHypergraphLayer,
)
from observation_v14 import (
    MCS_NODE_COUNT, MCS_NODE_DIM, EV_NODE_COUNT, EV_NODE_DIM,
    FCS_NODE_COUNT, FCS_NODE_DIM,
)
from observation_v17_hypergraph import V17_HYPERGRAPH_LAYOUT as LAYOUT


class LocalObservationEncoder(nn.Module):
    """Only local EV/FCS set pooling; no signed or MCS-to-MCS propagation."""

    def __init__(self, hidden_dim=10):
        super().__init__()
        self.mcs_encoder = _mlp(MCS_NODE_DIM, hidden_dim)
        self.ev_encoder = _mlp(EV_NODE_DIM, hidden_dim)
        self.fcs_encoder = _mlp(FCS_NODE_DIM, hidden_dim)
        self.local_ev_encoder = _mlp(hidden_dim + 3, hidden_dim)
        self.local_fcs_encoder = _mlp(hidden_dim + 3, hidden_dim)
        self.fusion = _mlp(hidden_dim * 5 + 2, hidden_dim)

    @staticmethod
    def unpack(state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if state.shape[-1] != LAYOUT.policy_self_dim:
            raise ValueError('v17_hypergraph local observation width mismatch')
        current = state[:, 0].long()
        offset = 1
        parts = []
        for count, width in ((MCS_NODE_COUNT, MCS_NODE_DIM),
                             (FCS_NODE_COUNT, FCS_NODE_DIM), (EV_NODE_COUNT, EV_NODE_DIM)):
            size = count * width
            parts.append(state[:, offset:offset + size].reshape(-1, count, width))
            offset += size
        ev_distance = state[:, offset:offset + LAYOUT.mcs_ev_pairs].reshape(
            -1, MCS_NODE_COUNT, EV_NODE_COUNT
        )
        offset += LAYOUT.mcs_ev_pairs
        fcs_distance = state[:, offset:offset + LAYOUT.mcs_fcs_pairs].reshape(
            -1, MCS_NODE_COUNT, FCS_NODE_COUNT
        )
        offset += LAYOUT.mcs_fcs_pairs
        byte_values = state[:, offset:].round().clamp(0, 255).to(torch.uint8)
        shifts = torch.arange(8, device=state.device, dtype=torch.uint8)
        bits = ((byte_values.unsqueeze(-1) >> shifts) & 1).reshape(state.shape[0], -1)
        ev_visible = bits[:, :LAYOUT.mcs_ev_pairs].bool().reshape(
            -1, MCS_NODE_COUNT, EV_NODE_COUNT
        )
        fcs_visible = bits[:, LAYOUT.mcs_ev_pairs:LAYOUT.visibility_bit_count].bool().reshape(
            -1, MCS_NODE_COUNT, FCS_NODE_COUNT
        )
        return current, *parts, ev_distance, fcs_distance, ev_visible, fcs_visible

    @staticmethod
    def primitive_masks(decoded):
        _current, mcs, _fcs, ev, _ed, _fd, visible, _fv = decoded
        active = (mcs[..., 8] < 0.5) & (mcs[..., 9] < 0.5)
        quasi = ev[..., 6] > 0.5
        return active, visible & quasi.unsqueeze(1) & active.unsqueeze(-1)

    @staticmethod
    def _pool(values, mask):
        count = mask.sum(dim=-1, keepdim=True)
        mean = (values * mask.unsqueeze(-1)).sum(dim=-2) / count.clamp_min(1)
        maximum = values.masked_fill(~mask.unsqueeze(-1), torch.finfo(values.dtype).min)
        maximum = maximum.max(dim=-2).values
        maximum = torch.where(count > 0, maximum, torch.zeros_like(maximum))
        return mean, maximum, count.to(values.dtype) / mask.shape[-1]

    def encode(self, decoded):
        current, mcs, fcs, ev, ed, fd, em, fm = decoded
        ev_h, fcs_h = self.ev_encoder(ev), self.fcs_encoder(fcs)
        pooled = []
        for raw, embedded, distance, mask, encoder in (
            (ev, ev_h, ed, em, self.local_ev_encoder),
            (fcs, fcs_h, fd, fm, self.local_fcs_encoder),
        ):
            relative = raw[:, None, :, :2] - mcs[:, :, None, :2]
            inputs = torch.cat((
                embedded.unsqueeze(1).expand(-1, MCS_NODE_COUNT, -1, -1),
                relative, distance.unsqueeze(-1),
            ), dim=-1)
            # Flatten explicitly to use standard eager GEMM backward kernels.
            values = encoder(inputs.reshape(-1, inputs.shape[-1])).reshape(
                *inputs.shape[:-1], -1
            )
            pooled.extend(self._pool(values, mask))
        mcs_h = self.fusion(torch.cat((self.mcs_encoder(mcs), *pooled), dim=-1))
        return current, mcs_h, fcs_h, ev_h

    def forward(self, state):
        return self.encode(self.unpack(state))


class V17HypergraphEncoder(nn.Module):
    def __init__(self, hidden_dim=10, hyperedge_count=3, membership_temperature=0.7):
        super().__init__()
        self.local_encoder = LocalObservationEncoder(hidden_dim)
        self.hypergraph = CandidateConditionedMCSHypergraphLayer(
            hidden_dim=hidden_dim, hyperedge_count=hyperedge_count,
            temperature=membership_temperature, dropout=0.05,
        )
        self.hypergraph_enabled = True
        self.record_diagnostics = False

    def set_diagnostics_enabled(self, enabled):
        self.record_diagnostics = bool(enabled)
        if not enabled:
            self.hypergraph._diagnostic_rows.clear()

    def set_hypergraph_enabled(self, enabled):
        self.hypergraph_enabled = bool(enabled)

    def _primitive_masks(self, state):
        return self.local_encoder.primitive_masks(self.local_encoder.unpack(state))

    def encode_policy_candidates(self, state, candidates):
        unbatched = state.dim() == 1
        if unbatched:
            state = state.unsqueeze(0)
        if candidates.dim() == 2:
            candidates = candidates.unsqueeze(0)
        decoded = self.local_encoder.unpack(state)
        current, mcs, fcs, ev = self.local_encoder.encode(decoded)
        own = mcs[torch.arange(mcs.shape[0], device=mcs.device), current]
        if self.hypergraph_enabled:
            active, quasi = self.local_encoder.primitive_masks(decoded)
            conditioned, _membership, _terms = self.hypergraph.forward_candidate_conditioned(
                mcs, ev, quasi, active, current, candidates,
                record_diagnostics=self.record_diagnostics,
            )
        else:
            conditioned = own.unsqueeze(1).expand(-1, candidates.shape[1], -1)
        result = current, own, conditioned, mcs, fcs, ev
        return tuple(x.squeeze(0) for x in result) if unbatched else result

    def pop_diagnostics(self, prefix):
        return self.hypergraph.pop_diagnostics(prefix.replace('_graph', '_hypergraph'))


class V17HypergraphActor(CandidateConditionedHypergraphActor):
    """Reuse v17 scoring/forward equations without constructing its backbone."""

    def __init__(self, hidden_dim=128, graph_hidden_dim=10,
                 hyperedge_count=3, membership_temperature=0.7):
        nn.Module.__init__(self)
        self.graph_encoder = V17HypergraphEncoder(
            graph_hidden_dim, hyperedge_count, membership_temperature
        )
        self.relation_encoder = _mlp(3, graph_hidden_dim)
        self.scorer = nn.Sequential(
            nn.Linear(graph_hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1),
        )
        self._logit_rows = []


class V17HypergraphCritic(CandidateConditionedHypergraphCritic):
    def __init__(self, original_global_dim, hidden_dim=128, graph_hidden_dim=10,
                 hyperedge_count=3, membership_temperature=0.7):
        nn.Module.__init__(self)
        self.original_global_dim = int(original_global_dim)
        self.graph_encoder = V17HypergraphEncoder(
            graph_hidden_dim, hyperedge_count, membership_temperature
        )
        self.relation_encoder = _mlp(3, graph_hidden_dim)
        self.candidate_encoder = _mlp(graph_hidden_dim * 3, graph_hidden_dim)
        self.value_head = nn.Sequential(
            nn.Linear(original_global_dim + graph_hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, 1),
        )
