"""Greedy semantics and full-horizon parity with the current physical rules."""
from dataclasses import asdict
from types import SimpleNamespace as NS
import random
import unittest
import numpy as np
from experiments.baselines.common import bootstrap
from experiments.baselines.greedy_emergency.policy import GreedyEmergencyPolicy
from experiments.baselines.greedy_gap.policy import GreedyGapPolicy
from experiments.baselines.greedy_common.environment import GreedyEngine,CandidateIDAdapter
from experiments.baselines.common.test_baselines import forbidden_learning_work,physical_state
from experiments.baselines.common.environment import legal_quasi,initial_world_hash
from observation import MCS_STAY_CANDIDATE_ID
from core import MCS
from lo_env import Engine
from lo_reward import RewardConfig


class ActorAdapter:
    def __init__(self,policy,world):self.policy,self.world=policy,world

    def decide(self,observations,global_state,context,uniforms,*,greedy=False):
        evs={e.id:e for e in self.world.EVs};choices=[]
        for o in observations:
            ids=[int(cid) for cid,valid in zip(o['candidate_ids'],o['low_candidate_mask']) if valid]
            selected=self.policy.select([evs[cid] for cid in ids if cid!=MCS_STAY_CANDIDATE_ID])
            choices.append(ids.index(selected))
        return choices,[0.]*len(choices),[0.]*len(choices)


class GreedyTests(unittest.TestCase):
    def test_urgency_uses_topk_formula_not_demand(self):
        evs=[NS(id=8,remain=10.5,need_power=1.),NS(id=9,remain=40.,need_power=100.)]
        self.assertEqual(GreedyEmergencyPolicy().select(evs),8)
        self.assertEqual(GreedyGapPolicy().select(evs),9)

    def test_empty_and_ties_keep_existing_candidate_order(self):
        for cls in (GreedyEmergencyPolicy,GreedyGapPolicy):
            self.assertEqual(cls().select([]),MCS_STAY_CANDIDATE_ID)
            evs=[NS(id=9,remain=20.,need_power=30.),NS(id=1,remain=20.,need_power=30.)]
            self.assertEqual(cls().select(evs),9)

    def test_gap_cannot_choose_outside_legal_topk_and_uniform_does_not_matter(self):
        evs=[NS(id=1,remain=20.,need_power=3.),NS(id=2,remain=30.,need_power=8.),
             NS(id=3,remain=40.,need_power=1000.)]
        ids=(MCS_STAY_CANDIDATE_ID,1,2)
        adapter=CandidateIDAdapter(GreedyGapPolicy(),evs)
        self.assertEqual([adapter.select(ids,u) for u in (0.,.2,.999)],[2,2,2])

    def test_selectors_do_not_consume_global_random_state(self):
        before=random.getstate();np_before=np.random.get_state()
        for cls in (GreedyEmergencyPolicy,GreedyGapPolicy):cls().select([NS(id=1,remain=20.,need_power=3.)])
        self.assertEqual(before,random.getstate())
        after=np.random.get_state()
        self.assertEqual(np_before[0],after[0]);np.testing.assert_array_equal(np_before[1],after[1])
        self.assertEqual(np_before[2:],after[2:])

    def parity(self,policy_class,seed):
        with forbidden_learning_work():mine=GreedyEngine(seed,200)
        reference=Engine(seed,200,RewardConfig());policy=policy_class()
        adapter=ActorAdapter(policy,reference.world)
        self.assertEqual(initial_world_hash(mine.world),initial_world_hash(reference.world))
        decisions=moves=0
        for _ in range(200):
            with forbidden_learning_work():a=mine.prepare(policy)
            b=reference.prepare(adapter)
            normalized=[{k:v for k,v in x.items() if k not in ('low_decision_id','low_candidate_priority_reward')} for x in b.actions]
            self.assertEqual(a.actions,normalized)
            for actor,action in zip(mine.world.agents,a.actions):
                if isinstance(actor,MCS) and action.get('requested_mode')=='Serve':
                    candidates=legal_quasi(actor,mine.world.FCSs);decisions+=1
                    self.assertEqual(action['low_candidate_id'],policy.select(candidates))
                    self.assertEqual(action['low_stay_selected'],not bool(candidates))
                    moves+=not action['low_stay_selected']
            with forbidden_learning_work():done=mine.execute(a)
            self.assertEqual(done,reference.execute(b))
            self.assertEqual(physical_state(mine),physical_state(reference))
            if done:break
        self.assertEqual(mine.step,200);self.assertGreater(moves,0)
        for field in ('ledger','opportunities','business_events'):self.assertFalse(hasattr(mine,field))
        print(f'GREEDY_PARITY {policy.display_name} seed{seed} steps200 decisions={decisions}',flush=True)

    def test_emergency_full_horizon_parity(self):self.parity(GreedyEmergencyPolicy,4100)
    def test_gap_full_horizon_parity(self):self.parity(GreedyGapPolicy,4101)


if __name__=='__main__':unittest.main()
