"""Shared epsilon-greedy online Q, frozen target Q, no policy/critic/auxiliary loss."""
from copy import deepcopy
from . import bootstrap
import numpy as np
import torch
from .model import QNetwork
from .observation import SCHEMA


class Agent:
    VERSION = 'gat_d3qn_shared_smdp_local_outcome_td_only_v1'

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
        current, mcs, fcs, ev = self.online.encoder(states[:1])
        own_indices = states[:, 0].long()
        candidates_ev = candidates[..., 6].long()
        own = mcs[0, own_indices]
        targets = ev[0, candidates_ev.clamp(0, ev.shape[1] - 1)] * (candidates_ev >= 0)[..., None]
        tasks = torch.cat((targets, candidates[..., 7:10]), -1) * masks[..., None]
        time = torch.full((len(observations), 1), float(remaining_time), device=self.device)
        h = self.online.trunk(torch.cat((own, tasks.flatten(1), time), -1))
        advantage = self.online.advantage(h)
        q = self.online.value(h) + advantage - advantage.mean(-1, keepdim=True)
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
