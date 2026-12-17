"""Read-only accounting checks, including task travel and step uniqueness."""
from pathlib import Path
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from experiments.baselines.nodeonly.self_feature.runtime import activated,OUTPUT
from experiments.baselines.nodeonly.inference import InferenceAgent,InferenceEngine
from experiments.baselines.nodeonly import model
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost,business_metrics
from experiments.baselines.common.test_baselines import physical_state
from config import RC_PRICE,POWER_UNIT
from core import euclidean_distance
from lo_reward import Ledger


class MetricTests(unittest.TestCase):
    def test_cost_includes_every_mcs_and_only_counts_each_step_once(self):
        world=NS(current_step=1,MCSs=[NS(id=i) for i in range(3)],
                 mcs_step_events={0:dict(movement_energy_kwh=1.,requested_mode='TaskProgress'),
                                  1:dict(movement_energy_kwh=2.,requested_mode='Serve'),
                                  2:dict(movement_energy_kwh=3.,requested_mode='Recharge')})
        cost=MovementCost();cost.observe(world)
        self.assertAlmostEqual(cost.value,6*RC_PRICE)
        with self.assertRaises(RuntimeError):cost.observe(world)
        world.current_step=3
        with self.assertRaises(RuntimeError):cost.observe(world)

    def test_full_scene_metrics_do_not_change_actions_or_physics(self):
        import torch
        torch.set_num_threads(1)
        with activated(),patch.object(Ledger,'__init__',side_effect=AssertionError('Reward called')),\
             patch.object(model.Critic,'forward',side_effect=AssertionError('Critic called')):
            agent,_=InferenceAgent.load(OUTPUT/'checkpoints/latest_model.pt','cpu')
            engine=InferenceEngine(4100,200);reference=InferenceEngine(4100,200)
            cost=MovementCost();measured=0.
            for _ in range(200):
                before={m.id:tuple(m.pos) for m in engine.world.MCSs}
                a=engine.prepare(agent);b=reference.prepare(agent)
                self.assertEqual(a.actions,b.actions)
                done=engine.execute(a);self.assertEqual(done,reference.execute(b))
                cost.observe(engine.world)
                measured+=sum(euclidean_distance(*before[m.id],*m.pos)/1000*POWER_UNIT*RC_PRICE
                              for m in engine.world.MCSs)
                self.assertEqual(physical_state(engine),physical_state(reference))
                if done:break
            final=business_metrics(engine.world,cost)
            self.assertAlmostEqual(final['mcs_cost'],measured,places=9)
            self.assertGreater(final['mcs_cost'],final['mcs_nonservice_movement_cost'])
            self.assertEqual(final['charge_success_rate'],engine.current['charge_success_rate'])
            for key in ('total_ev_charging_net_profit','avg_ev_charging_delay_min'):
                self.assertEqual(final[key],engine.current[key])
            self.assertAlmostEqual(final['total_ev_charging_net_profit'],
                final['mcs_ev_charging_profit']+final['fcs_ev_charging_profit']-final['mcs_nonservice_movement_cost'])
            for key,objects in [('avg_mcs_idle_time_min',engine.world.MCSs),('avg_fcs_idle_time_min',engine.world.FCSs)]:
                self.assertEqual(final[key],np.mean([o.total_idle_time_min for o in objects]))
            self.assertEqual(cost.last_step,200)


if __name__=='__main__':unittest.main()
