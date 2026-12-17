"""Semantic reward tests, physical parity, observable inputs and TD/restart tests."""
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import copy
import json
import pickle
import tempfile
import unittest
import numpy as np
import torch
from . import bootstrap
from .agent import Agent
from .environment import TrainingEngine, InferenceEngine
from .inference import InferenceAgent
from .learning import update, double_bootstrap
from .observation import ObservationBuilder, LAYOUT, COUNTS, TIME_SCALE_MIN
from .replay import Episode, Observation, Replay, batch
from .reward import MakespanReward, scheduled_finish
from lo_reward import RewardConfig
from .rollout import collect
from .train import Config, validate, source_hashes, main
from experiments.baselines.common.test_baselines import physical_state
from experiments.baselines.gat_d3qn.environment import TrainingEngine as ReferenceEngine
from experiments.baselines.gat_d3qn.train import Config as ReferenceConfig
from experiments.baselines.gat_d3qn.model import QNetwork as ReferenceQ, Encoder as ReferenceEncoder
from experiments.baselines.gat_d3qn.agent import Agent as ReferenceAgent
from experiments.baselines.gat_d3qn.replay import Episode as ReferenceEpisode, Replay as ReferenceReplay
from experiments.baselines.gat_d3qn.learning import update as reference_update
from .model import QNetwork, Encoder
from experiments.baselines.gat_d3qn.model import Attention as ReferenceAttention
from config import CHARGE_SPEED_PER_MIN, MAX_CHARGE_PER_SESSION_KWH


class OriginalPolicy:
    def choose(self, observations, time, uniforms=None, *, greedy=True):
        choices = [int(np.flatnonzero(o['low_candidate_mask'])[-1]) for o in observations]
        return choices, [0.] * len(choices)


class ReferencePolicy:
    def choose(self, observations, time):
        self.observations = observations
        return OriginalPolicy().choose(observations, time)[0]
    def decide(self, observations, global_state, context, uniforms, *, greedy=False):
        self.observations=observations
        choices=OriginalPolicy().choose(observations,context[0])[0]
        return choices,[0.]*len(choices),[0.]*len(choices)


def world(step=0):
    return NS(current_step=step, EVs=[])


def request(key, minutes, kind='FCS'):
    provider = NS(pos=[104., 30.], is_arrive=True)
    return NS(id=key, is_charged=True, charge_provider_type=kind,
              charge_provider=provider, charge_pos=[104., 30.], pos=[104., 30.],
              is_arrive=True, charge_time_remain_min=minutes, fail_charge=False)


class OriginalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_reward_is_max_scheduled_finish_not_clock_or_total_latency(self):
        w = world(); tracker = MakespanReward(w)
        first = request(1, 20); w.EVs.append(first)
        self.assertEqual(tracker.observe(w, 0)['reward'], -20.)
        # Physical clock advances but no assignment: no reward and no moving estimate.
        w.current_step = 1; first.charge_time_remain_min = 1.
        self.assertEqual(tracker.observe(w, 0)['reward'], 0.)
        w.EVs.append(request(2, 10))  # F=5+10=15, parallel under existing F=20.
        self.assertEqual(tracker.observe(w, 0)['reward'], 0.)
        w.EVs.append(request(3, 30))  # F=5+30=35, increment 15.
        self.assertEqual(tracker.observe(w, 0)['reward'], -15.)
        w.EVs.append(NS(id=4, is_charged=False, fail_charge=True))
        self.assertEqual(tracker.observe(w, 0)['reward'], 0.)
        self.assertEqual(tracker.finishes, {1:20., 2:15., 3:35.})
        self.assertAlmostEqual(sum(e['reward'] for e in tracker.events), tracker.initial-tracker.value)
        # Reset-time assignments are the baseline, not a new reward.
        w.EVs.pop(); reset = MakespanReward(w)
        self.assertEqual(reset.initial, 35.)
        self.assertEqual(reset.observe(w, 1)['reward'], 0.)

    def test_mcs_rendezvous_uses_slower_arrival_and_no_future_track(self):
        w = world(2); e = request(1, 20, 'MCS')
        e.pos=[104.001, 30.]; e.is_arrive=False
        e.charge_provider.pos=[104.02, 30.]; e.charge_provider.is_arrive=False
        from .reward import remaining_travel_min
        expected = 10+max(remaining_travel_min(e,e.charge_pos),
                          remaining_travel_min(e.charge_provider,e.charge_pos))+20
        self.assertAlmostEqual(scheduled_finish(w,e), expected)
        e.track = object()  # Future trajectory is not consulted.
        self.assertAlmostEqual(scheduled_finish(w,e), expected)

    def test_five_fields_degrees_and_candidate_parity_without_local_reward(self):
        with patch('lo_reward.Ledger.__init__', side_effect=AssertionError('local ledger used')):
            engine = TrainingEngine(42,200)
            prepared = engine.prepare(OriginalPolicy(),greedy=True)
        encoder = Agent().online.encoder
        obs = prepared.observations[0]
        state = torch.from_numpy(obs['low_self_state'])[None]
        own,mcs,fcs,ev,edges = encoder.unpack(state)
        self.assertEqual(tuple(mcs.shape),(1,10,5))
        self.assertEqual(tuple(fcs.shape),(1,5,5))
        self.assertEqual(tuple(ev.shape),(1,300,5))
        t,s = encoder.unsigned_edges(edges)
        degree = torch.bincount(t,minlength=sum(COUNTS))-1
        raw = torch.cat((mcs,fcs,ev),1)[0]
        torch.testing.assert_close(raw[:,2],degree.float()/314)
        torch.testing.assert_close(raw[:,2],raw[:,3])
        np.testing.assert_allclose(raw[15:,0],
            np.array([e.need_power for e in engine.world.EVs])/CHARGE_SPEED_PER_MIN/TIME_SCALE_MIN,rtol=1e-6)
        ref=ReferenceEngine(42,200,RewardConfig()); policy=ReferencePolicy(); other=ref.prepare(policy)
        self.assertEqual(prepared.actions, other.actions)
        for a,b in zip(prepared.observations,policy.observations):
            for field in ('low_candidates','low_candidate_mask','candidate_ids'):
                np.testing.assert_array_equal(a[field],b[field])

    def test_full_200_steps_physics_and_topk_identical(self):
        engine, reference = TrainingEngine(43,200), ReferenceEngine(43,200,RewardConfig())
        policy, other = OriginalPolicy(), ReferencePolicy()
        decisions=0
        for _ in range(200):
            a,b=engine.prepare(policy,greedy=True),reference.prepare(other)
            self.assertEqual(a.actions,b.actions)
            for obs,ref in zip(a.observations,other.observations):
                np.testing.assert_array_equal(obs['candidate_ids'],ref['candidate_ids'])
                np.testing.assert_array_equal(obs['low_candidate_mask'],ref['low_candidate_mask'])
                decisions+=1
            done=engine.execute(a)
            self.assertEqual(done,reference.execute(b))
            self.assertEqual(physical_state(engine),physical_state(reference))
            if done: break
        self.assertEqual(engine.step,200)
        self.assertAlmostEqual(sum(e['reward'] for e in engine.makespan.events),
                               engine.makespan.initial-engine.makespan.value)
        print(f'ORIGINAL_PARITY seed43 steps200 decisions={decisions}',flush=True)

    def test_global_rewards_use_exact_reference_serve_boundaries_and_discount(self):
        episode=Episode()
        def prep(own,serve,step):
            state=np.zeros(LAYOUT.policy_self_dim,np.float32);state[0]=own
            return NS(observations=[dict(low_self_state=state,
                low_candidates=np.zeros((10,10),np.float32),low_candidate_mask=np.ones(10,bool))],
                selected=[0],mcs_ids=[own],remaining_time=1.,action_indices=[0],
                actions=[dict(low_decision_id=step*1000+own,serve_option_id=serve)])
        episode.add(prep(0,1,0),0,1);episode.reward(0,-2)
        episode.reward(2,-3)
        episode.add(prep(1,2,3),3,1);episode.reward(3,-4)
        episode.add(prep(0,3,5),5,1);episode.reward(5,-5)
        reference=ReferenceEpisode();reference.rows=[dict(r) for r in episode.rows]
        closed={1:4,2:7};cfg=Config()
        reference.finish(0,episode.credits,closed,8,cfg)
        episode.finish(closed,8,cfg)
        for a,b in zip(episode.rows,reference.rows):
            for key in ('reward','undiscounted_reward','duration','discount','terminal'):
                self.assertEqual(a[key],b[key])
        a,b,c=episode.rows
        self.assertAlmostEqual(a['reward'],-2-.99**2*3-.99**3*4)
        self.assertTrue(a['terminal']);self.assertIsNone(a['next_observation'])
        self.assertEqual(a['duration'],4)
        self.assertAlmostEqual(b['reward'],-4-.99**2*5)
        self.assertTrue(b['terminal']);self.assertEqual(b['duration'],4)
        self.assertEqual(c['reward'],-5);self.assertTrue(c['terminal'])

    def test_td_trains_gat_and_dueling_heads_with_frozen_target(self):
        torch.manual_seed(42); agent=Agent()
        cfg=replace(Config(),max_steps=12,batch_size=8,microbatch=2,warmup=8,gradient_steps=2)
        metrics,episode,events,_=collect(agent,cfg,1)
        self.assertEqual(metrics['reward_reconcile_error'],0.)
        self.assertEqual(metrics['per_mcs_team_reward_reconcile_error'],0.)
        replay=Replay();replay.extend(episode.rows)
        before={n:p.detach().clone() for n,p in agent.online.named_parameters()}
        loss=update(agent,replay,cfg)
        self.assertEqual(loss['learner_steps'],2);self.assertEqual(loss['auxiliary_loss'],0.)
        for prefix in ('encoder.layers.0','encoder.layers.1','value','advantage'):
            self.assertTrue(any(not torch.equal(before[n],p) for n,p in agent.online.named_parameters()
                                if n.startswith(prefix)),prefix)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in agent.target.parameters()))
        online=torch.tensor([[2.,100.,1.]])
        target=torch.tensor([[4.,999.,20.]])
        mask=torch.tensor([[True,False,True]])
        self.assertEqual(double_bootstrap(online,target,mask).item(),4.)

    def test_local_q_includes_three_relations_and_excludes_disconnected_non_candidates(self):
        torch.manual_seed(3);agent=Agent();engine=TrainingEngine(42,10)
        prepared=engine.prepare(agent,greedy=True)
        trajectory=Episode();trajectory.add(prepared,0,1)
        inputs=batch([r['observation'] for r in trajectory.rows],'cpu')
        self.assertEqual(agent.online.trunk[0].in_features,735)
        with torch.no_grad():
            q=agent.online(*inputs)
            self.assertEqual(q.masked_fill(~inputs[2],-torch.inf).argmax(-1).tolist(),prepared.selected)
            for col in (8,9):
                altered=inputs[1].clone();altered[...,col]+=inputs[2]*.5
                self.assertFalse(torch.equal(q,agent.online(inputs[0],altered,inputs[2],inputs[3])))
            # A node outside all candidate slots cannot enter the head directly.
            used=set(inputs[1][...,6].long().flatten().tolist())
            outside=next(i for i in range(300) if i not in used)
            isolated=inputs[0].clone();isolated[:,1+LAYOUT.node_feature_dim:]=0
            expected=agent.online(isolated,*inputs[1:])
            altered=isolated.clone();altered[:,1+(10+5)*5+outside*5]+=100
            torch.testing.assert_close(expected,agent.online(altered,*inputs[1:]),rtol=0,atol=0)
        choices,_=agent.choose(prepared.observations,1.,[0. for _ in prepared.selected],greedy=False)
        self.assertTrue(all(obs['low_candidate_mask'][a] for a,obs in zip(choices,prepared.observations)))

    def test_only_raw_features_and_reward_differ_from_reference(self):
        a,b=asdict(Config()),asdict(ReferenceConfig());a.pop('reward');b.pop('reward')
        self.assertEqual(a,b)
        self.assertIs(QNetwork.forward,ReferenceQ.forward)
        self.assertIs(Encoder.forward,ReferenceEncoder.forward)
        self.assertIs(Encoder.unsigned_edges,ReferenceEncoder.unsigned_edges)
        self.assertIs(Agent.choose,ReferenceAgent.choose)
        self.assertIs(Agent.decide,ReferenceAgent.decide)
        self.assertIs(Replay,ReferenceReplay)
        self.assertIs(update,reference_update)
        torch.manual_seed(7);mine=QNetwork();reference=ReferenceQ()
        own={k:v for k,v in mine.state_dict().items() if not k.startswith('encoder.')}
        others={k:v for k,v in reference.state_dict().items() if not k.startswith('encoder.')}
        self.assertEqual({k:tuple(v.shape) for k,v in own.items()},{k:tuple(v.shape) for k,v in others.items()})
        reference.encoder=copy.deepcopy(mine.encoder)
        reference.load_state_dict(mine.state_dict())
        agent=Agent();engine=TrainingEngine(42,5);prepared=engine.prepare(agent,greedy=True)
        trajectory=Episode();trajectory.add(prepared,0,1)
        inputs=batch([r['observation'] for r in trajectory.rows],'cpu')
        with torch.no_grad():torch.testing.assert_close(mine(*inputs),reference(*inputs),rtol=0,atol=0)

    def test_legacy_v1_weights_have_separate_read_only_inference(self):
        from .legacy_agent_v1 import Agent as LegacyAgent,SCHEMA as LEGACY_SCHEMA
        from .legacy_model_v1 import QNetwork as LegacyNetwork
        legacy=LegacyNetwork().eval();holder=NS(online=legacy,device=torch.device('cpu'))
        engine=TrainingEngine(42,5);prepared=engine.prepare(OriginalPolicy(),greedy=True)
        expected=LegacyAgent.choose(holder,prepared.observations,1.,greedy=True)[0]
        with tempfile.TemporaryDirectory(dir=bootstrap.HERE/'results') as folder:
            path=Path(folder)/'v1.pt'
            torch.save(dict(version=LegacyAgent.VERSION,schema=LEGACY_SCHEMA,
                online=legacy.state_dict(),metadata={}),path)
            restored,_=InferenceAgent.load(path,'cpu')
            self.assertEqual(restored.choose(prepared.observations,1.),expected)
            with self.assertRaises(ValueError):Agent.load(path)

    def test_checkpoint_replay_and_optimizer_resume(self):
        torch.manual_seed(7);agent=Agent();cfg=replace(Config(),max_steps=10,
            batch_size=8,microbatch=2,warmup=8,gradient_steps=1)
        _,episode,_,_=collect(agent,cfg,1);replay=Replay(100,8);replay.extend(episode.rows)
        update(agent,replay,cfg)
        with tempfile.TemporaryDirectory(dir=bootstrap.HERE/'results') as folder:
            path=Path(folder)/'latest.pt'
            agent.save(path,dict(config=asdict(cfg)),replay)
            restored,_,other=Agent.load(path,training=True)
            self.assertEqual([r['decision_id'] for r in replay.sample(8)],
                             [r['decision_id'] for r in other.sample(8)])
            update(agent,replay,cfg);update(restored,other,cfg)
            for a,b in zip(agent.online.parameters(),restored.online.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            for a,b in zip(agent.target.parameters(),restored.target.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            infer,meta=InferenceAgent.load(path,'cpu')
            self.assertFalse(hasattr(infer,'target'))
            self.assertEqual(len(other),len(replay))

    def test_protocol_and_source_isolation(self):
        validate(Config())
        for cfg in (replace(Config(),seed=4100),replace(Config(),eval_seed=4100),
                    replace(Config(),microbatch=129)):
            with self.assertRaises(ValueError):validate(cfg)
        hashes=source_hashes()
        self.assertIn('experiments/baselines/gat_d3qn_original/reward.py',hashes)
        self.assertIn('experiments/baselines/gat_d3qn/model.py',hashes)
        # Versions and feature schemas continue to isolate the two models.
        from experiments.baselines.gat_d3qn.agent import Agent as Adapted
        self.assertNotEqual(Agent.VERSION,Adapted.VERSION)


if __name__=='__main__':
    (bootstrap.HERE/'results').mkdir(exist_ok=True)
    unittest.main()
