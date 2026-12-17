"""Own local-only task heads/checkpoints; shared tested graph encoders only."""
import lo_bootstrap
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical
from global_xor_sgcn_v15 import GlobalXorSGCNEncoder
from agent_v15_gcn_fresh import FreshGCNEncoder
from global_signed_graph_v15 import gather_policy_nodes
from node_features_v15 import OPTIMIZED_SCHEMA


def graph_encoder(model):
    if model == 'xorsgcn':
        return GlobalXorSGCNEncoder(32, node_features='optimized')
    if model == 'gcn':
        return FreshGCNEncoder(node_features='optimized', dimension_profile='width32')
    raise ValueError(model)


class Actor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.graph_encoder = graph_encoder(model)
        self.mcs_projection = nn.Linear(65, 32)
        self.ev_projection = nn.Linear(64, 32)
        self.relation_bias = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
        self.stay_cost = nn.Linear(65, 1)
        nn.init.zeros_(self.stay_cost.weight); nn.init.zeros_(self.stay_cost.bias)
        self.success_bias = nn.Parameter(torch.tensor(4.))

    def forward(self, states, candidates, context):
        current, mcs, _, ev = self.graph_encoder(states)
        own, targets, relation = gather_policy_nodes(current, mcs, ev, candidates)
        own = torch.cat((own, context[:, :1]), -1)
        q, k = F.normalize(self.mcs_projection(own), dim=-1), F.normalize(self.ev_projection(targets), dim=-1)
        distances = (q[:, None] - k).square().sum(-1)
        distances = torch.where(relation[..., 0] > .5, 4 * self.stay_cost(own).sigmoid(), distances)
        return -distances / .5 + self.relation_bias(relation).squeeze(-1), self.success_bias - 2 * distances


class Critic(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.graph_encoder = graph_encoder(model)
        self.relation_encoder = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.candidate_encoder = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.value_head = nn.Sequential(nn.Linear(217, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, states, candidates, masks, global_state, context):
        current, mcs, _, ev = self.graph_encoder(states)
        own, targets, relation = gather_policy_nodes(current, mcs, ev, candidates)
        h = self.candidate_encoder(torch.cat((own[:, None].expand_as(targets), targets, self.relation_encoder(relation)), -1))
        mean = (h * masks[..., None]).sum(1) / masks.sum(1, keepdim=True)
        maximum = h.masked_fill(~masks[..., None], torch.finfo(h.dtype).min).max(1).values
        return self.value_head(torch.cat((global_state, context, own, mean, maximum), -1)).squeeze(-1)


class Agent:
    VERSION = 'local_outcome_v1'

    def __init__(self, model, device='cpu', actor_lr=3e-4, critic_lr=5e-4):
        self.model, self.device = model, torch.device(device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.actor, self.critic = Actor(model).to(self.device), Critic(model).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

    @staticmethod
    def distribution(logits, masks):
        if not masks.any(-1).all():
            raise ValueError('No legal action')
        return Categorical(logits=logits.masked_fill(~masks, torch.finfo(logits.dtype).min))

    @torch.no_grad()
    def decide(self, observations, global_state, context, uniforms, *, greedy=False):
        if not observations:
            return [], [], []
        self.actor.eval(); self.critic.eval()
        tensor = lambda x, dtype=torch.float32: torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)
        states = tensor([o['low_self_state'] for o in observations])
        candidates = tensor([o['low_candidates'] for o in observations])
        masks = tensor([o['low_candidate_mask'] for o in observations], torch.bool)
        n = len(observations)
        contexts = tensor(np.broadcast_to(context, (n, 5)).copy())
        logits, _ = self.actor(states, candidates, contexts)
        distribution = self.distribution(logits, masks)
        probabilities = distribution.probs.cpu().numpy()
        actions = []
        for row, uniform in zip(probabilities, uniforms):
            if greedy:
                actions.append(int(row.argmax()))
            else:
                p = row.astype(np.float64); cdf = np.cumsum(p / p.sum()); cdf[-1] = 1.
                actions.append(int(np.searchsorted(cdf, uniform, side='right')))
        action_tensor = torch.tensor(actions, device=self.device)
        if not masks.gather(1, action_tensor[:, None]).all():
            raise RuntimeError('Sampled illegal action')
        values = self.critic(states, candidates, masks, tensor(np.broadcast_to(global_state, (n, 20)).copy()), contexts)
        return actions, distribution.log_prob(action_tensor).cpu().tolist(), values.cpu().tolist()

    def save(self, path, metadata):
        torch.save(dict(version=self.VERSION, model=self.model, raw_features=OPTIMIZED_SCHEMA,
            actor=self.actor.state_dict(), critic=self.critic.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(), critic_optimizer=self.critic_optimizer.state_dict(),
            metadata=metadata), path)

    @classmethod
    def load(cls, path, device='cpu', *, optimizers=False):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload['version'] != cls.VERSION or payload['raw_features'] != OPTIMIZED_SCHEMA:
            raise ValueError('Wrong experiment/version/features')
        cfg = payload['metadata']['config']
        result = cls(payload['model'], device, cfg['actor_lr'], cfg['critic_lr'])
        result.actor.load_state_dict(payload['actor']); result.critic.load_state_dict(payload['critic'])
        if optimizers:
            result.actor_optimizer.load_state_dict(payload['actor_optimizer'])
            result.critic_optimizer.load_state_dict(payload['critic_optimizer'])
        return result, payload['metadata']
