"""CPU regression checks for dropout-free PPO sampling and replay."""
from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import train as base_train
from config import MCS_CRITIC_STATE_DIM, MCS_HIGH_FEAT_DIM
from global_gcn_v15 import HomogeneousGCNMAPPOAgent
from global_unsigned_graph_v15 import (
    HomogeneousUnsignedMAPPOAgent, RelationUnsignedMAPPOAgent,
)
from memory_efficient_ppo_v16 import memory_efficient_ppo_update
from reward_v14 import V14OutcomeRewardBuilder
from train_v15_outcome_reward import V15OutcomeRewardEnv
from v15_nodeonly import V15NodeOnlyMAPPOAgent
from v15_signed_graph import V15SignedGraphMAPPOAgent


class PPODropoutChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def _collect(self, agent_class):
        torch.manual_seed(42)
        agent = agent_class(
            MCS_CRITIC_STATE_DIM - MCS_HIGH_FEAT_DIM,
            hidden_dim=32, device='cpu',
        )
        agent.set_graph_diagnostics_enabled(False)
        agent.train()
        with patch.object(sys, 'argv', [
            'train', '--seed', '3000', '--max-steps', '12',
            '--fixed-high-threshold',
        ]):
            args = base_train.parse_args()
        args.share_low_graph_snapshots = True
        args.low_self_state_shared_prefix_dim = 1
        with patch.object(base_train, 'MultiAgentEnv', V15OutcomeRewardEnv), \
                patch.object(base_train, 'RewardBuilder', V14OutcomeRewardBuilder):
            try:
                _row, high, low = base_train.collect_episode(agent, args, 1)
            finally:
                V15OutcomeRewardEnv.instances.pop(3000, None)
        self.assertGreater(len(low), 0)
        self.assertFalse(agent.deterministic_low_actions)
        self._assert_dropout_disabled(agent)
        return agent, high, low

    def _assert_dropout_disabled(self, agent):
        # Parent training mode and parameter gradients must remain available.
        self.assertTrue(agent.low_actor.training)
        self.assertTrue(agent.low_critic.training)
        dropout = [m for network in (agent.low_actor, agent.low_critic)
                   for m in network.modules() if isinstance(m, torch.nn.Dropout)]
        self.assertTrue(dropout)
        self.assertTrue(all(not m.training for m in dropout))
        self.assertTrue(all(p.requires_grad for p in agent.low_actor.parameters()))

    def _assert_replay(self, agent, low):
        data = low.as_tensors(agent.device)
        self.assertTrue((data['low_masks'].sum(-1) > 1).any())
        # Collection shares one graph among MCSs.  Replay deliberately mixes
        # graphs/timesteps and changes batch size and order.
        permutation = torch.randperm(len(low))
        with torch.no_grad():
            for indices in permutation.split(7):
                log_probs, _ = agent.evaluate_low(
                    data['low_self_states'][indices],
                    data['low_candidates'][indices],
                    data['low_masks'][indices],
                    data['low_actions'][indices],
                )
                torch.testing.assert_close(
                    log_probs, data['old_low_log_probs'][indices],
                    rtol=0, atol=2e-6,
                )

    def _assert_update(self, agent, high, low, updater, **kwargs):
        before = {
            name: p.detach().clone()
            for name, p in agent.low_actor.graph_encoder.named_parameters()
        }
        # Simulate a caller or resume/pretraining routine re-enabling dropout.
        agent.train()
        metrics = updater(
            agent, high, low, 1, 64, 64, .2, .01, .01, .5,
            train_high=False, **kwargs,
        )
        self._assert_dropout_disabled(agent)
        self.assertLess(metrics['low_preupdate_logprob_max_abs_error'], 2e-6)
        self.assertLess(metrics['low_preupdate_ratio_std'], 2e-6)
        self.assertAlmostEqual(metrics['low_preupdate_ratio_mean'], 1., places=6)
        self.assertGreater(metrics['low_actor_grad_norm'], 0.)
        self.assertGreater(metrics['low_critic_grad_norm'], 0.)
        self.assertTrue(any(
            not torch.equal(before[name], p)
            for name, p in agent.low_actor.graph_encoder.named_parameters()
        ))

    def test_rollout_replay_and_ppo_for_v15_family(self):
        for cls in (
            HomogeneousGCNMAPPOAgent, HomogeneousUnsignedMAPPOAgent,
            RelationUnsignedMAPPOAgent, V15SignedGraphMAPPOAgent,
            V15NodeOnlyMAPPOAgent,
        ):
            with self.subTest(architecture=cls.ARCHITECTURE):
                agent, high, low = self._collect(cls)
                self._assert_replay(agent, low)
                self._assert_update(agent, high, low, base_train.ppo_update)

    def test_accelerated_microbatch_ppo_reapplies_dropout_policy(self):
        agent, high, low = self._collect(V15SignedGraphMAPPOAgent)
        # Use the same graph network to isolate the accelerated PPO path.
        agent.ppo_actor_parameters = list(agent.low_actor.parameters())
        agent.ppo_critic_parameters = list(agent.low_critic.parameters())
        self._assert_update(
            agent, high, low, memory_efficient_ppo_update,
            low_microbatch_size=16, diagnostic_chunk_size=7,
        )

    def test_policy_preserves_dropout_probability_and_other_module_modes(self):
        actor = torch.nn.Sequential(
            torch.nn.Linear(3, 3), torch.nn.Dropout(.7), torch.nn.LayerNorm(3),
        )
        actor.train()
        agent = SimpleNamespace(low_actor=actor)
        self.assertEqual(base_train.disable_ppo_dropout(agent), 1)
        self.assertEqual(actor[1].p, .7)
        self.assertTrue(actor.training)
        self.assertTrue(actor[2].training)
        value = torch.randn(5, 3)
        torch.testing.assert_close(actor(value), actor(value), rtol=0, atol=0)
        actor(value).square().sum().backward()
        self.assertIsNotNone(actor[0].weight.grad)


if __name__ == '__main__':
    unittest.main()
