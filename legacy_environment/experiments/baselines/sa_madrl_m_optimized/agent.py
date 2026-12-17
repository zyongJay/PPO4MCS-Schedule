"""Shared annealed epsilon-greedy Double-DQN agent."""
from copy import deepcopy
from . import bootstrap
import numpy as np
import torch
from .features import SCHEMA
from .model import QNetwork


class InferenceAgent:
    def __init__(self, online, device='cpu'):
        self.online, self.device = online, torch.device(device)

    @torch.no_grad()
    def choose(self, observations, remaining_time=None, uniforms=None, *, greedy=True):
        if not observations:
            return []
        self.online.eval()
        features = torch.as_tensor(np.stack([o['mf_features'] for o in observations]), device=self.device)
        masks = torch.as_tensor(np.stack([o['low_candidate_mask'] for o in observations]),
                                device=self.device, dtype=torch.bool)
        q = self.online(features, masks)
        if not torch.isfinite(q).all():
            raise FloatingPointError('Nonfinite Q')
        actions = q.masked_fill(~masks, -torch.inf).argmax(-1).cpu().numpy()
        if not greedy:
            if uniforms is None or len(uniforms) != len(observations):
                raise ValueError('Exploration requires one uniform per MCS')
            for index, uniform in enumerate(uniforms):
                if uniform < self.epsilon:
                    legal = np.flatnonzero(observations[index]['low_candidate_mask'])
                    actions[index] = legal[min(int(uniform / self.epsilon * len(legal)), len(legal) - 1)]
        return actions.tolist()

    @classmethod
    def load(cls, path, device='cpu'):
        data = torch.load(path, map_location='cpu', weights_only=False)
        if data['version'] != Agent.VERSION or data['schema'] != SCHEMA:
            raise ValueError('Wrong optimized SA-MADRL-M checkpoint/schema')
        online = QNetwork().to(device)
        online.load_state_dict(data['online']); online.eval()
        return cls(online, device), data['metadata']


class Agent(InferenceAgent):
    VERSION = 'sa_madrl_m_optimized_mf3_mass_set_dueling_double_q_v1'

    def __init__(self, device='cpu', learning_rate=1e-3,
                 epsilon_start=1., epsilon_end=.05, epsilon_steps=50000):
        super().__init__(QNetwork().to(device), device)
        self.target = deepcopy(self.online).to(self.device).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.epsilon_start, self.epsilon_end, self.epsilon_steps = (
            float(epsilon_start), float(epsilon_end), int(epsilon_steps))
        self.interaction_steps = 0
        self.gradient_steps = self.target_updates = 0

    @property
    def epsilon(self):
        fraction = min(self.interaction_steps / self.epsilon_steps, 1.)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def decide(self, observations, global_state, context, uniforms, *, greedy=False):
        actions = self.choose(observations, context[0], uniforms, greedy=greedy)
        if not greedy:
            self.interaction_steps += 1
        return actions, [0.] * len(actions), [0.] * len(actions)

    def save(self, path, metadata, replay=None):
        torch.save(dict(version=self.VERSION, schema=SCHEMA, online=self.online.state_dict(),
            target=self.target.state_dict(), optimizer=self.optimizer.state_dict(),
            interaction_steps=self.interaction_steps, gradient_steps=self.gradient_steps,
            target_updates=self.target_updates, metadata=metadata, replay=replay), path)

    @classmethod
    def load(cls, path, device='cpu', *, training=False):
        data = torch.load(path, map_location='cpu', weights_only=False)
        if data['version'] != cls.VERSION or data['schema'] != SCHEMA:
            raise ValueError('Wrong optimized SA-MADRL-M checkpoint/schema')
        cfg = data['metadata']['config']
        result = cls(device, cfg['learning_rate'], cfg['epsilon_start'],
                     cfg['epsilon_end'], cfg['epsilon_steps'])
        result.online.load_state_dict(data['online']); result.target.load_state_dict(data['target'])
        result.interaction_steps = data['interaction_steps']
        result.gradient_steps = data['gradient_steps']; result.target_updates = data['target_updates']
        if training:
            if data['replay'] is None:
                raise ValueError('Exact resume requires replay state')
            result.optimizer.load_state_dict(data['optimizer'])
        return result, data['metadata'], data['replay'] if training else None
