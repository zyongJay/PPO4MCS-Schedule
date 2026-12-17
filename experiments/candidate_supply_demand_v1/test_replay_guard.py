from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch
import torch
from . import runtime, train, ppo
from xa_rollout import collect
from po_ppo import update as original_update


class ReplayGuardTests(unittest.TestCase):
    def test_normal_ppo_math_weights_optimizer_and_metrics_are_unchanged(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        agent = runtime.Agent(); other = deepcopy(agent)
        cfg = replace(train.Config(), max_steps=8, epochs=2, minibatch=128, microbatch=32)
        _, buffer, _, _ = collect(agent, cfg, 1)
        copied = deepcopy(buffer)
        a, b = original_update(agent, buffer, cfg, 1), ppo.update(other, copied, cfg, 1)
        self.assertEqual(list(a), list(b))
        for key in a:
            if key != 'ppo_seconds':
                self.assertEqual(a[key], b[key], key)
        for name in ('actor', 'critic'):
            for key, value in getattr(agent, name).state_dict().items():
                torch.testing.assert_close(value, getattr(other, name).state_dict()[key], rtol=0, atol=0)
        self.assertEqual(agent.actor_optimizer.state_dict()['param_groups'], other.actor_optimizer.state_dict()['param_groups'])

    def test_material_and_stochastic_errors_cannot_bypass_guard(self):
        torch.set_num_threads(1); agent = runtime.Agent()
        with self.assertRaises(RuntimeError):
            ppo.verify_numeric_replay(agent, None, 128, .001, 1)
        agent.actor.extra_dropout = torch.nn.Dropout(.1)
        with self.assertRaises(RuntimeError):
            ppo.verify_numeric_replay(agent, None, 128, 3e-5, 1)

    def test_fallback_requires_original_logs_and_full_policy_agreement(self):
        class Actor(torch.nn.Module):
            base = -5.
            drift = 3e-5
            bad_group = False
            def forward(self, states, candidates, context):
                bias = self.drift if len(states) == 1 else (.01 if self.bad_group else 0.)
                logits = torch.tensor([[self.base + bias, 0.]]).expand(len(states), -1)
                return logits, None
        class Agent:
            device = 'cpu'
            actor = Actor()
            distribution = staticmethod(runtime.Agent.distribution)
        class Buffer:
            rows = [dict(graph_id=0, episode=1177), dict(graph_id=0, episode=1177)]
            def __len__(self): return 2
            def batch(self, ids, device):
                n = len(ids)
                logs = torch.distributions.Categorical(logits=torch.tensor([[Agent.actor.base, 0.]])).log_prob(torch.tensor([0]))
                return dict(states=torch.zeros(n,1),candidates=torch.zeros(n,2,10),
                    context=torch.zeros(n,5),mask=torch.ones(n,2,dtype=torch.bool),
                    action=torch.zeros(n,dtype=torch.long),old_log_prob=logs.expand(n))
        agent, buffer = Agent(), Buffer()
        with patch.object(ppo, 'AUDIT_PATH', None):
            result = ppo.verify_numeric_replay(agent, buffer, 1, 3e-5, 148)
            self.assertEqual(result['checked_rollout_groups'], 1)
            self.assertLess(result['max_probability_difference'], 1e-5)
            agent.actor.bad_group = True
            with self.assertRaises(RuntimeError): ppo.verify_numeric_replay(agent, buffer, 1, 3e-5, 148)
            agent.actor.bad_group = False; agent.actor.base = 0.; agent.actor.drift = 8e-5
            with self.assertRaises(RuntimeError): ppo.verify_numeric_replay(agent, buffer, 1, 4e-5, 148)


if __name__ == '__main__':
    unittest.main()
