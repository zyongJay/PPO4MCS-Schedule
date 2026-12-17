"""Feature equivalence, physical/reward parity, PPO gradients and restart tests."""
from contextlib import ExitStack
from dataclasses import replace, asdict
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from experiments.baselines.nodeonly import bootstrap
from experiments.baselines.nodeonly.model import Agent
from experiments.baselines.nodeonly.observation import NodeObservationBuilder, SELF_DIM
from experiments.baselines.nodeonly.environment import NodeTrainingEngine
from experiments.baselines.nodeonly.inference import InferenceAgent, InferenceEngine
from experiments.baselines.nodeonly.rollout import collect
from experiments.baselines.nodeonly.train import Config, main
from experiments.baselines.common.test_baselines import physical_state
from lo_env import Engine
from lo_reward import RewardConfig, Ledger
from po_ppo import update
from node_features_v15 import OptimizedGraphSnapshotBuilder, OPTIMIZED_LAYOUT
from observation_v15 import GlobalSignedGraphSnapshotBuilder


def compact(state):
    a = 1 + OPTIMIZED_LAYOUT.mcs_features
    b = a + OPTIMIZED_LAYOUT.fcs_features
    return np.r_[state[:a], state[b:b + OPTIMIZED_LAYOUT.ev_features]].astype(np.float32)


def no_graphs():
    stack = ExitStack()
    for cls, method in [(OptimizedGraphSnapshotBuilder, 'build'),
                         (GlobalSignedGraphSnapshotBuilder, '_relations'),
                         (GlobalSignedGraphSnapshotBuilder, '_edge_bits')]:
        stack.enter_context(patch.object(cls, method, side_effect=AssertionError('NodeOnly used graph topology')))
    return stack


class ReferenceAdapter:
    def __init__(self, agent):
        self.agent = agent

    def decide(self, observations, *args, **kwargs):
        converted = [dict(o, low_self_state=compact(o['low_self_state'])) for o in observations]
        return self.agent.decide(converted, *args, **kwargs)


class NodeOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_full_horizon_features_physics_and_reward_match(self):
        torch.manual_seed(42)
        agent = Agent()
        with no_graphs():
            mine = NodeTrainingEngine(4100, 200, RewardConfig())
        reference = Engine(4100, 200, RewardConfig())
        checks = 0
        for _ in range(200):
            with no_graphs():
                a = mine.prepare(agent)
            b = reference.prepare(ReferenceAdapter(agent))
            self.assertEqual(a.actions, b.actions)
            for x, y in zip(a.observations, b.observations):
                np.testing.assert_array_equal(x['low_self_state'], compact(y['low_self_state']))
                np.testing.assert_array_equal(x['low_candidates'], y['low_candidates'])
                np.testing.assert_array_equal(x['low_candidate_mask'], y['low_candidate_mask'])
                checks += 1
            with no_graphs():
                done = mine.execute(a)
            self.assertEqual(done, reference.execute(b))
            self.assertEqual(physical_state(mine), physical_state(reference))
            self.assertEqual(mine.ledger.rows, reference.ledger.rows)
            self.assertEqual(mine.business_events, reference.business_events)
            if done:
                break
        self.assertEqual(mine.step, 200)
        self.assertGreater(checks, 0)
        print(f'NODE_PARITY seed4100 steps200 decisions={checks}; raw features/actions/physical state/reward identical', flush=True)

    def test_no_cross_node_read_and_actor_time_only(self):
        torch.manual_seed(17)
        agent = Agent(); cfg = replace(Config(), max_steps=8)
        _, buf, _, _ = collect(agent, cfg, 1)
        b = buf.batch([0], 'cpu')
        logits, _ = agent.actor(b['states'], b['candidates'], b['context'])
        value = agent.critic(b['states'], b['candidates'], b['mask'], b['global_state'], b['context'])
        changed = b['states'].clone()
        own = int(changed[0,0]); other_mcs = (own + 1) % 10
        changed[:, 1 + other_mcs * 18:1 + (other_mcs + 1) * 18] += 100
        used = set(b['candidates'][0,:,6].long().tolist())
        other_ev = next(i for i in range(300) if i not in used)
        begin = 1 + 180 + other_ev * 13
        changed[:, begin:begin + 13] -= 100
        torch.testing.assert_close(agent.actor(changed,b['candidates'],b['context'])[0], logits, rtol=0, atol=0)
        torch.testing.assert_close(agent.critic(changed,b['candidates'],b['mask'],b['global_state'],b['context']), value, rtol=0, atol=0)
        context = b['context'].clone(); context[:,1:] += 999
        torch.testing.assert_close(agent.actor(b['states'],b['candidates'],context)[0], logits, rtol=0, atol=0)
        self.assertFalse(set(map(id,agent.actor.parameters())) & set(map(id,agent.critic.parameters())))
        self.assertFalse(any(isinstance(m,torch.nn.Dropout) for m in agent.actor.modules()))

    def test_ppo_updates_both_node_encoders_and_replay(self):
        torch.manual_seed(42)
        agent = Agent(); cfg = replace(Config(), max_steps=20, epochs=1, minibatch=64, microbatch=16)
        with no_graphs():
            row, buf, _, _ = collect(agent,cfg,1)
            before = {n:p.detach().clone() for n,p in agent.actor.named_parameters()}
            metrics = update(agent,buf,cfg,1)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'],2e-5)
        self.assertAlmostEqual(row['reward_reconcile_error'],0.)
        self.assertAlmostEqual(row['margin_reconcile_error'],0.)
        for prefix in ['node_encoder.mcs_encoder','node_encoder.ev_encoder']:
            self.assertTrue(any(not torch.equal(before[n],p) for n,p in agent.actor.named_parameters() if n.startswith(prefix)))
        self.assertTrue(all(torch.isfinite(p).all() for p in list(agent.actor.parameters())+list(agent.critic.parameters())))
        self.assertEqual(metrics['auxiliary_loss'],0.)
        self.assertEqual(buf.batch([0],'cpu')['states'].shape[1],SELF_DIM)

    def test_actor_only_inference_physical_parity_without_reward(self):
        torch.manual_seed(42); agent = Agent()
        adapter = InferenceAgent(agent.actor,'cpu')
        with no_graphs(), patch.object(Ledger,'__init__',side_effect=AssertionError('Inference computed reward')):
            inference = InferenceEngine(4101,200)
        training = NodeTrainingEngine(4101,200,RewardConfig())
        for _ in range(200):
            with no_graphs(), patch.object(Ledger,'__init__',side_effect=AssertionError('Inference computed reward')), \
                 patch.object(agent.critic,'forward',side_effect=AssertionError('Inference called Critic')):
                a = inference.prepare(adapter)
                done = inference.execute(a)
            b = training.prepare(agent,greedy=True)
            self.assertEqual(a.actions,[{k:v for k,v in x.items() if k not in ('low_decision_id','low_candidate_priority_reward')} for x in b.actions])
            self.assertEqual(done,training.execute(b))
            self.assertEqual(physical_state(inference),physical_state(training))
            if done: break
        self.assertEqual(inference.step,200)
        self.assertFalse(hasattr(inference,'ledger'))

    def test_training_save_resume_matches_uninterrupted(self):
        base = ['--device','cpu','--max-steps','4','--episodes-per-update','1',
                '--epochs','1','--minibatch','16','--microbatch','8',
                '--eval-count','1','--eval-every','1','--checkpoint-every','1']
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'resumed',Path(tmp)/'continuous'
            main(base+['--episodes','1','--output-dir',str(a)])
            main(base+['--episodes','2','--output-dir',str(a),'--resume',str(a/'checkpoints/latest_model.pt')])
            main(base+['--episodes','2','--output-dir',str(b)])
            pa=torch.load(a/'checkpoints/latest_model.pt',weights_only=False)
            pb=torch.load(b/'checkpoints/latest_model.pt',weights_only=False)
            for group in ('actor','critic'):
                for name in pa[group]:
                    torch.testing.assert_close(pa[group][name],pb[group][name],rtol=0,atol=0)
            loaded,meta=Agent.load(a/'checkpoints/latest_model.pt',optimizers=True)
            self.assertEqual(meta['episode'],2)
            self.assertTrue(loaded.actor_optimizer.state)
            self.assertTrue((a/'convergence_curves.png').is_file())
            with self.assertRaises(ValueError):
                main(base+['--episodes','1','--output-dir',str(a)])

if __name__=='__main__':
    unittest.main()
