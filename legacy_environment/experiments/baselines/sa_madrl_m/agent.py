"""Parameter-shared masked Q decisions and independent hard target network."""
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
        masks = torch.as_tensor(np.stack([o['low_candidate_mask'] for o in observations]), device=self.device)
        if not masks.any(-1).all():
            raise ValueError('No legal action')
        q = self.online(features)
        if not torch.isfinite(q).all():
            raise FloatingPointError('Nonfinite Q')
        actions = q.masked_fill(~masks, -torch.inf).argmax(-1).cpu().tolist()
        if not greedy:
            if uniforms is None or len(uniforms) != len(observations):
                raise ValueError('Exploration needs independent uniforms')
            for i, uniform in enumerate(uniforms):
                if uniform < self.epsilon:
                    legal = np.flatnonzero(observations[i]['low_candidate_mask'])
                    actions[i] = int(legal[min(int(uniform / self.epsilon * len(legal)), len(legal) - 1)])
        return actions

    @classmethod
    def load(cls, path, device='cpu'):
        data = torch.load(path, map_location='cpu', weights_only=False)
        if data['version'] != Agent.VERSION or data['schema'] != SCHEMA:
            raise ValueError('Wrong SA-MADRL-M raw mean-field checkpoint/schema')
        online = QNetwork().to(device)
        online.load_state_dict(data['online']); online.eval()
        return cls(online, device), data['metadata']


class Agent(InferenceAgent):
    VERSION = 'sa_madrl_m_raw_mf3_local_outcome_settled_td_v1'

    def __init__(self, device='cpu', learning_rate=.005, epsilon=.1):
        super().__init__(QNetwork().to(device), device)
        self.target = deepcopy(self.online).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.epsilon = epsilon
        self.environment_steps = self.gradient_steps = self.target_copies = 0

    def decide(self, observations, global_state, context, uniforms, *, greedy=False):
        actions = self.choose(observations, uniforms=uniforms, greedy=greedy)
        # Legacy Prepared fields are compatibility metadata, not PPO/GAE.
        return actions, [0.] * len(actions), [0.] * len(actions)

    def save(self, path, metadata):
        torch.save(dict(version=self.VERSION, schema=SCHEMA, online=self.online.state_dict(),
            target=self.target.state_dict(), optimizer=self.optimizer.state_dict(),
            environment_steps=self.environment_steps, gradient_steps=self.gradient_steps,
            target_copies=self.target_copies, metadata=metadata), path)

    @classmethod
    def restore(cls, path, device='cpu'):
        data = torch.load(path, map_location='cpu', weights_only=False)
        if data['version'] != cls.VERSION or data['schema'] != SCHEMA:
            raise ValueError('Wrong SA-MADRL-M raw mean-field checkpoint/schema')
        cfg = data['metadata']['config']
        agent = cls(device, cfg['learning_rate'], cfg['epsilon'])
        agent.online.load_state_dict(data['online']); agent.target.load_state_dict(data['target'])
        agent.optimizer.load_state_dict(data['optimizer'])
        for key in ('environment_steps', 'gradient_steps', 'target_copies'):
            setattr(agent, key, data[key])
        return agent, data['metadata']
