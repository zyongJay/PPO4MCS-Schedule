"""Checks specific to masking: physical parity, input isolation and PPO replay."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import torch
from experiments.baselines.nodeonly.self_feature.runtime import activated, SCHEMA, VERSION
from experiments.baselines.nodeonly import model, observation
from experiments.baselines.nodeonly.environment import NodeTrainingEngine
from experiments.baselines.nodeonly.inference import InferenceAgent
from experiments.baselines.nodeonly.rollout import collect
from experiments.baselines.nodeonly.train import Config
from experiments.baselines.common.test_baselines import physical_state
from po_ppo import update

OriginalSnapshot = observation.NodeSnapshotBuilder
original_counts = OriginalSnapshot.counts


def masked(states):
    states = states.copy()
    states[..., 1:181].reshape(-1, 10, 18)[..., -4:] = 0
    states[..., 181:].reshape(-1, 300, 13)[..., -4:] = 0
    return states


class ReferenceSnapshot(OriginalSnapshot):
    counts = original_counts


class ReferenceAdapter:
    def __init__(self, agent):
        self.agent = agent

    def decide(self, observations, *args, **kwargs):
        observations = [dict(o, low_self_state=masked(o['low_self_state'])) for o in observations]
        return self.agent.decide(observations, *args, **kwargs)


class SelfFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_full_horizon_only_counts_change_physics_and_reward_match(self):
        torch.manual_seed(42)
        agent = model.Agent()
        reference = NodeTrainingEngine(4100, 200, Config().reward)
        reference.world.obs_builder.graph_builder = ReferenceSnapshot(reference.world)
        decisions = 0
        nonzero_original = False
        with activated():
            mine = NodeTrainingEngine(4100, 200, Config().reward)
            for _ in range(200):
                a = mine.prepare(agent)
                b = reference.prepare(ReferenceAdapter(agent))
                self.assertEqual(a.actions, b.actions)
                for x, y in zip(a.observations, b.observations):
                    xs, ys = x['low_self_state'], y['low_self_state']
                    np.testing.assert_array_equal(xs, masked(ys))
                    nonzero_original |= bool(np.any(ys != xs))
                    np.testing.assert_array_equal(x['low_candidates'], y['low_candidates'])
                    np.testing.assert_array_equal(x['low_candidate_mask'], y['low_candidate_mask'])
                    decisions += 1
                np.testing.assert_array_equal(a.global_state, b.global_state)
                np.testing.assert_array_equal(a.context, b.context)
                done = mine.execute(a)
                self.assertEqual(done, reference.execute(b))
                self.assertEqual(physical_state(mine), physical_state(reference))
                self.assertEqual(mine.ledger.rows, reference.ledger.rows)
                self.assertEqual(mine.business_events, reference.business_events)
                if done:
                    break
            self.assertEqual(mine.step, 200)
        self.assertTrue(nonzero_original)
        self.assertGreater(decisions, 0)
        self.assertIs(observation.NodeSnapshotBuilder.counts, original_counts)
        print(f'ZERO_COUNT_PARITY seed4100 steps200 decisions={decisions}', flush=True)

    def test_same_initial_parameters_masked_gradients_and_replay(self):
        torch.manual_seed(42)
        original = model.Agent()
        torch.manual_seed(42)
        with activated():
            agent = model.Agent()
            for group in ('actor', 'critic'):
                for key, value in getattr(original, group).state_dict().items():
                    torch.testing.assert_close(value, getattr(agent, group).state_dict()[key], rtol=0, atol=0)
            cfg = replace(Config(), max_steps=20, epochs=1, minibatch=64, microbatch=16)
            with patch('experiments.baselines.nodeonly.observation._pairwise_within_range',
                       side_effect=AssertionError('Masked variant computed neighborhood counts')):
                row, buffer, _, _ = collect(agent, cfg, 1)
            batch = buffer.batch(list(range(len(buffer))), 'cpu')
            np.testing.assert_array_equal(batch['states'].numpy(), masked(batch['states'].numpy()))
            before = {g: {k:v.clone() for k,v in getattr(agent,g).state_dict().items()}
                      for g in ('actor','critic')}
            metrics = update(agent, buffer, cfg, 1)
            self.assertLess(metrics['preupdate_logprob_max_abs_error'], 2e-5)
            self.assertAlmostEqual(row['reward_reconcile_error'], 0, places=10)
            for group in ('actor','critic'):
                after = getattr(agent,group).state_dict()
                for kind in ('mcs','ev'):
                    key = f'node_encoder.{kind}_encoder.0.weight'
                    torch.testing.assert_close(before[group][key][:,-4:], after[key][:,-4:], rtol=0, atol=0)
                    self.assertFalse(torch.equal(before[group][key][:,:-4], after[key][:,:-4]))
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 'model.pt'
                agent.save(p, dict(config=dict(actor_lr=cfg.actor_lr,critic_lr=cfg.critic_lr)))
                payload = torch.load(p, weights_only=False)
                self.assertEqual(payload['version'], VERSION)
                self.assertEqual(payload['raw_features'], SCHEMA)
                loaded, _ = model.Agent.load(p, optimizers=True)
                actor_only, _ = InferenceAgent.load(p, 'cpu')
                for k,v in agent.actor.state_dict().items():
                    torch.testing.assert_close(v, loaded.actor.state_dict()[k], rtol=0, atol=0)
                    torch.testing.assert_close(v, actor_only.actor.state_dict()[k], rtol=0, atol=0)
                with patch.object(model.Agent, 'VERSION', 'baseline_nodeonly_ppo_local_outcome_v1'):
                    with self.assertRaises(ValueError):
                        model.Agent.load(p)


if __name__ == '__main__':
    unittest.main()
