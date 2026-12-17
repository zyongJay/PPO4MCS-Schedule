"""Shared epsilon-greedy online Q, frozen target Q, no policy/critic/auxiliary loss."""
from copy import deepcopy
from . import bootstrap
import numpy as np
import torch
from .legacy_model_v1 import QNetwork
SCHEMA = {'version': 'paper_style_charging_observation_v1', 'raw_dimensions': [5, 5, 5], 'fields': ['workload_minutes/1000', 'outgoing_transport_kwh/max_session_kwh', 'in_degree/314', 'out_degree/314', 'assignment_status'], 'graph': 'unsigned union of existing physical relations, bidirectional, self loops only inside GAT', 'graph_semantics': 'physical service and competition, NOT a task dependency DAG', 'transfer_proxy': 'sum of movement energy on incident MCS-EV, FCS-EV and MCS-FCS edges; no same-type transport', 'degree': 'binary adjacency excluding self; reciprocal graph gives equal in and out degree', 'workload': {'ev': 'need_power / charging_power', 'mcs': 'remaining assigned service or recharge minutes', 'fcs': 'sum occupied slots remaining charge minutes'}, 'assignment_status': {'ev': {'inactive': -3, 'failed': -2, 'unassigned': -1, 'FCS': 0, 'MCS': 1}, 'mcs': {'unavailable': -2, 'idle': -1, 'EV_service': 0, 'FCS_recharge': 1}, 'fcs': '-1 if empty, 0 if partially occupied, 1 if full'}, 'q_readout': 'all node embeddings in fixed ID order + current MCS embedding + candidate embeddings/Stay flag + remaining time', 'candidate_distance_or_energy_features': False, 'optimized_raw_features': False, 'original_four_neighbor_counts': False, 'graph_degree_features': True, 'reward': 'negative incremental scheduled makespan, no outcome or auxiliary terms'}


class Agent:
    VERSION = 'gat_d3qn_paper_observation_makespan_td_only_v1'

    def __init__(self, device='cpu', learning_rate=1e-3, epsilon_start=1., epsilon_end=.05, epsilon_steps=50000):
        self.device = torch.device(device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.online = QNetwork().to(self.device)
        self.target = deepcopy(self.online).to(self.device).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.epsilon_start, self.epsilon_end, self.epsilon_steps = epsilon_start, epsilon_end, epsilon_steps
        self.environment_steps = 0
        self.gradient_steps = 0

    @property
    def epsilon(self):
        fraction = min(self.environment_steps / self.epsilon_steps, 1.)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    @torch.no_grad()
    def choose(self, observations, remaining_time, uniforms=None, *, greedy=True):
        if not observations:
            return [], []
        self.online.eval()
        tensor = lambda x, dtype=torch.float32: torch.as_tensor(np.asarray(x), device=self.device, dtype=dtype)
        states = tensor([o['low_self_state'] for o in observations])
        candidates = tensor([o['low_candidates'] for o in observations])
        masks = tensor([o['low_candidate_mask'] for o in observations], torch.bool)
        if not masks.any(-1).all():
            raise ValueError('Q state has no legal action')
        # All simultaneous decisions share one graph; encode it only once.
        _, mcs, fcs, ev = self.online.encoder(states[:1])
        time = torch.full((len(observations),), float(remaining_time), device=self.device)
        q = self.online.readout(states[:, 0].long(), mcs, fcs, ev, candidates, masks, time)
        q = q.masked_fill(~masks, -torch.inf).cpu().numpy()
        actions = q.argmax(-1)
        if not greedy:
            for i, uniform in enumerate(uniforms):
                if uniform < self.epsilon:
                    legal = np.flatnonzero(observations[i]['low_candidate_mask'])
                    index = min(int(uniform / self.epsilon * len(legal)), len(legal) - 1)
                    actions[i] = legal[index]
        return actions.tolist(), [float(values[action]) for values, action in zip(q, actions)]

    def decide(self, observations, global_state, context, uniforms, *, greedy=False):
        actions, values = self.choose(observations, context[0], uniforms, greedy=greedy)
        if not greedy:
            self.environment_steps += 1
        # Prepared's compatibility fields are not PPO transitions or value baselines.
        return actions, [0.] * len(actions), values

    def save(self, path, metadata, replay=None):
        torch.save(dict(version=self.VERSION, schema=SCHEMA, online=self.online.state_dict(),
            target=self.target.state_dict(), optimizer=self.optimizer.state_dict(),
            environment_steps=self.environment_steps, gradient_steps=self.gradient_steps,
            metadata=metadata, replay=replay), path)

    @classmethod
    def load(cls, path, device='cpu', *, training=False):
        data = torch.load(path, map_location='cpu', weights_only=False)
        if data['version'] != cls.VERSION or data['schema'] != SCHEMA:
            raise ValueError('Wrong GAT-D3QN checkpoint/schema')
        cfg = data['metadata']['config']
        result = cls(device, cfg['learning_rate'], cfg['epsilon_start'], cfg['epsilon_end'], cfg['epsilon_steps'])
        result.online.load_state_dict(data['online']); result.target.load_state_dict(data['target'])
        result.environment_steps, result.gradient_steps = data['environment_steps'], data['gradient_steps']
        if training:
            if data['replay'] is None:
                raise ValueError('Exact resume requires the latest checkpoint with replay state')
            result.optimizer.load_state_dict(data['optimizer'])
        return result, data['metadata'], data['replay'] if training else None
