"""Frozen v1 global-Q model, retained only for historical checkpoint inference."""
from . import bootstrap
import torch
from torch import nn
from torch.nn import functional as F
from config import TOP_K_MCS_CANDIDATES
from global_signed_graph_v15 import GlobalSignedGraphEncoder, DIRECTED_RELATIONS, gather_policy_nodes
from .observation import LAYOUT
from observation_v15 import MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT

COUNTS = (MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT)
NODE_COUNT = sum(COUNTS)
OFFSETS = dict(mcs=0, fcs=COUNTS[0], ev=COUNTS[0] + COUNTS[1])


class Attention(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.transform = nn.Linear(width, width, bias=False)
        self.attention = nn.Parameter(torch.empty(2 * width))
        nn.init.xavier_uniform_(self.transform.weight)
        nn.init.normal_(self.attention, std=(2 * width) ** -.5)

    def forward(self, nodes, target, source):
        h = self.transform(nodes)
        left, right = self.attention.chunk(2)
        scores = torch.sigmoid(F.leaky_relu((h[target] * left).sum(-1)
                                            + (h[source] * right).sum(-1), negative_slope=.2))
        maximum = scores.new_full((len(h),), -torch.inf)
        maximum.scatter_reduce_(0, target, scores.detach(), reduce='amax', include_self=True)
        exp = (scores - maximum[target]).exp()
        denominator = exp.new_zeros(len(h)); denominator.index_add_(0, target, exp)
        weights = exp / denominator[target].clamp_min(1e-12)
        output = h.new_zeros(h.shape)
        output.index_add_(0, target, weights[:, None] * F.relu(h[source]))
        return output


class Encoder(GlobalSignedGraphEncoder):
    """Inherit only the tested snapshot codec, not signed attention or routing."""
    def __init__(self):
        nn.Module.__init__(self)
        self.snapshot_layout, self.raw_node_dims = LAYOUT, (5, 5, 5)
        self.input_encoders = nn.ModuleList([nn.Linear(width, 64) for width in self.raw_node_dims])
        self.layers = nn.ModuleList([Attention(), Attention()])
        for kind, count in zip(('mcs', 'fcs', 'ev'), COUNTS):
            self.register_buffer('_' + kind + '_tri', torch.triu_indices(count, count, offset=1), persistent=False)

    def unsigned_edges(self, edge_bytes):
        decoded = self.decode_edges(edge_bytes)
        batch_size = len(edge_bytes)
        parts = []
        for relation, (_, target_type, source_type) in DIRECTED_RELATIONS.items():
            batch, target, source = decoded[relation]
            parts.append((batch * NODE_COUNT + target + OFFSETS[target_type],
                          batch * NODE_COUNT + source + OFFSETS[source_type]))
        index = torch.arange(batch_size * NODE_COUNT, device=edge_bytes.device)
        parts.append((index, index))
        # Relation blocks partition node-type pairs; every physical edge occurs once per direction.
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    def forward(self, states):
        current, mcs, fcs, ev, edge_bytes = self.unpack(states)
        nodes = torch.cat([F.relu(encoder(raw)) for encoder, raw in
                           zip(self.input_encoders, (mcs, fcs, ev))], 1)
        target, source = self.unsigned_edges(edge_bytes)
        nodes = nodes.reshape(-1, 64)
        for layer in self.layers:
            nodes = layer(nodes, target, source)
        nodes = nodes.reshape(len(states), NODE_COUNT, 64)
        return current, nodes[:, :COUNTS[0]], nodes[:, COUNTS[0]:OFFSETS['ev']], nodes[:, OFFSETS['ev']:]


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.trunk = nn.Sequential(nn.Linear(NODE_COUNT*64 + 64 + TOP_K_MCS_CANDIDATES*65 + 1, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.value = nn.Linear(128, 1)
        self.advantage = nn.Linear(128, TOP_K_MCS_CANDIDATES)

    def readout(self, current, mcs, fcs, ev, candidates, mask, remaining_time):
        if not mask.any(-1).all():
            raise ValueError('Q state has no legal action')
        if len(mcs) == 1 and len(current) > 1:
            mcs, fcs, ev = (v.expand(len(current), -1, -1) for v in (mcs, fcs, ev))
        own, targets, relation = gather_policy_nodes(current, mcs, ev, candidates)
        # Only action identity/Stay flag is exposed; distances and margins are masked out.
        tasks = torch.cat((targets, relation[..., :1]), -1) * mask[..., None]
        global_state = torch.cat((mcs, fcs, ev), 1).flatten(1)
        h = self.trunk(torch.cat((global_state, own, tasks.flatten(1), remaining_time.reshape(-1, 1)), -1))
        advantage = self.advantage(h)
        return self.value(h) + advantage - advantage.mean(-1, keepdim=True)

    def forward(self, states, candidates, mask, remaining_time):
        return self.readout(*self.encoder(states), candidates, mask, remaining_time)
