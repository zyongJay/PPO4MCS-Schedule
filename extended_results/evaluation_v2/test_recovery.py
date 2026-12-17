"""Small recovery regressions; temporary outputs only, no model training."""
import csv
import json
import math
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import detour
import protocol
import run
import worker


class RecoveryTests(unittest.TestCase):
    def test_actual_position_geometry(self):
        distance = lambda x,y,u,v: math.hypot(x-u,y-v)*1000
        self.assertAlmostEqual(detour.geometric_detour_km((0,0),(1,1),(2,0),distance),
                               2*math.sqrt(2)-2)
        self.assertEqual(detour.geometric_detour_km((0,0),(1,0),(2,0),distance),0)
        # The old baseline could use a different, much farther track point.
        actual = detour.geometric_detour_km((0,0),(1,1),(2,0),distance)
        legacy = 2*math.sqrt(2)-distance(-2,0,2,0)/1000
        self.assertGreater(actual,0)
        self.assertLess(legacy,0)

    def test_failed_cell_does_not_cancel_others(self):
        cases = [protocol.case(ev=n) for n in (100,200,300,400)]
        attempted = []
        def execute(c,check=False):
            attempted.append(c['ev'])
            if c['ev']==200: raise ValueError('injected cell failure')
        with patch.object(run,'execute',execute):
            results = run.parallel(cases,2)
        self.assertCountEqual(attempted,[100,200,300,400])
        self.assertEqual(sum(v['ok'] for v in results.values()),3)
        self.assertFalse(results[run.label(cases[1])]['ok'])

    def test_resume_rows_and_reject_duplicate(self):
        c = protocol.case(model='Greedy-gap',ev=100)
        row = dict(scenario_seed=4100,steps=200,model=c['model'],num_ev=100,
                   num_mcs=10,checkpoint_episode='')
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'scenarios.csv'
            protocol.write_csv(path,[row])
            self.assertEqual(list(worker.load_rows(path,c,None)),[4100])
            protocol.write_csv(path,[row],append=True)
            with self.assertRaises(ValueError): worker.load_rows(path,c,None)

    def test_old_partial_preserved_before_replay(self):
        c = protocol.case(model='Greedy-gap',ev=100)
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            protocol.write_json(out/'manifest.json',dict(case=c,checkpoint_sha256=None,
                                                        metric_version='old_raw_detour'))
            (out/'scenarios.csv').write_text('scenario_seed,charge_success_rate\n4100,0.85\n')
            with patch.object(worker,'folder',return_value=out):
                actual, archived = worker.prepare_output(c,None,'test',{}, {})
                self.assertEqual(actual,out)
                self.assertEqual(len(archived),1)
                self.assertIn('4100,0.85',archived[0].read_text())
                self.assertFalse((out/'scenarios.csv').exists())
                current = json.loads((out/'manifest.json').read_text())
                self.assertEqual(current['metric_version'],protocol.METRIC_VERSION)
                _, archived_again = worker.prepare_output(c,None,'test',{}, {})
                self.assertEqual(archived_again,[])

    def test_scene_failure_keeps_other_seed_rows(self):
        c = protocol.case(model='Greedy-gap',ev=100)
        attempted = []
        def collect(c,agent,Engine,episode,seed,*args):
            attempted.append(seed)
            if seed==4101: raise ValueError('injected scene failure')
            return dict(scenario_seed=seed,model=c['model'])
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            with (patch.object(sys,'argv',['worker.py','--case-json',json.dumps(c)]),
                  patch.object(worker,'CODE',out), patch.object(worker,'OURS',out),
                  patch.object(worker,'SEEDS',[4100,4101,4102]),
                  patch.object(worker,'load',return_value=(None,None,None,None)),
                  patch.object(worker,'install_environment',return_value={}),
                  patch.object(detour,'install'),
                  patch.object(worker,'legacy_references',return_value=[]),
                  patch.object(worker,'prepare_output',return_value=(out,[])),
                  patch.object(worker,'collect',collect)):
                with self.assertRaises(SystemExit) as raised: worker.main()
            self.assertEqual(raised.exception.code,3)
            self.assertEqual([int(r['scenario_seed']) for r in protocol.read_csv(out/'scenarios.csv')],
                             [4100,4102])
            self.assertEqual(attempted,[4100,4101,4102,4101])
            self.assertTrue((out/'partial.json').exists())
            self.assertFalse((out/'completed.json').exists())
            self.assertEqual(list(json.loads((out/'scene_errors.json').read_text())['active']),['4101'])


if __name__=='__main__': unittest.main()
