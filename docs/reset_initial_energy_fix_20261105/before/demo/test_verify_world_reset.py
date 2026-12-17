"""Regression checks for route identity and fresh-scene training entry points.

No optimizer updates or historical evaluation outputs are used. Run this file
with the project's Python; --evidence optionally saves the diagnostic counts.
"""
import argparse
from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
for directory in (ROOT, DEMO):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/world-reset-regression-mpl')

from environment import MultiAgentEnv
from world import World

SEEDS = (42, 4100, 4199)
EVIDENCE = []


def identities(world):
    return [(e.id, tuple(e.pos), float(e.remain), e.track_index,
             float(e.total_distance), tuple(e.destination),
             tuple(tuple(p) for p in e.track), float(e.need_power))
            for e in world.EVs]


class WorldResetChecks(unittest.TestCase):
    def setUp(self):
        self.previous_cwd = Path.cwd()
        os.chdir(DEMO)
        self.addCleanup(os.chdir, self.previous_cwd)

    def assert_aligned(self, world, flow, seed):
        mismatched = [e.id for e in world.EVs
                      if not e.track or list(e.pos) != list(e.track[e.track_index])]
        EVIDENCE.append(dict(flow=flow, seed=seed, ev_count=len(world.EVs),
                             mismatched_EV_count=len(mismatched)))
        self.assertEqual(mismatched, [], f'{flow}, seed={seed}: {mismatched[:10]}')

    def test_demo_adapters_keep_the_fresh_scene(self):
        # Load demo adapters before experiment bootstraps add other train modules.
        for module, name in [('train_v11', 'V11MultiAgentEnv'),
                             ('train_v12', 'V12MultiAgentEnv'),
                             ('train_v13', 'V13MultiAgentEnv'),
                             ('train_v14', 'V14MultiAgentEnv'),
                             ('train_v15', 'V15MultiAgentEnv')]:
            with self.subTest(adapter=name), redirect_stdout(io.StringIO()):
                Env = getattr(importlib.import_module(module), name)
                env = Env(42)
                before = identities(env.world)
                with patch.object(World, 'reset_world',
                                  side_effect=AssertionError('Unexpected second scene reset')):
                    observations = env.reset()
                self.assertEqual(identities(env.world), before)
                self.assertEqual(len(observations), len(env.world.agents))
                self.assert_aligned(env.world, name, 42)
                Env.instances.pop(42, None)

    def test_demo_flow_keeps_constructor_positions_and_energy(self):
        for seed in SEEDS:
            with self.subTest(seed=seed), redirect_stdout(io.StringIO()):
                env = MultiAgentEnv(seed)
                before = identities(env.world)
                with patch.object(World, 'reset_world',
                                  side_effect=AssertionError('Unexpected second scene reset')):
                    observations = env.reset()
                self.assertEqual(identities(env.world), before)
                self.assertEqual(len(observations), len(env.world.agents))
                self.assert_aligned(env.world, 'demo_training_entry', seed)

    def test_ours_flow_keeps_constructor_positions_and_energy(self):
        from experiments.candidate_cross_channel_v1 import train
        import torch
        torch.set_num_threads(1)
        Engine = train.base.collect.__globals__['Engine']
        self.assertIs(Engine.__init__.__globals__['World'], World)
        original_init = World.init_world
        constructed = {}

        def record_init(instance):
            original_init(instance)
            constructed[id(instance)] = identities(instance)

        for seed in SEEDS:
            with self.subTest(seed=seed), patch.object(World, 'init_world', record_init):
                with patch.object(World, 'reset_world',
                                  side_effect=AssertionError('Unexpected second scene reset')):
                    engine = Engine(seed, 200, train.Config().reward)
                self.assertEqual(identities(engine.world), constructed[id(engine.world)])
                self.assertEqual(engine.step, 0)
                self.assertTrue(engine.world.agents)
                self.assert_aligned(engine.world, 'OURS_training_entry', seed)

    def test_reset_restores_each_ev_own_route_after_motion(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                world = World(seed, verbose=False)
                routes = [(tuple(tuple(p) for p in e.track), tuple(e.destination),
                           float(e.total_distance)) for e in world.EVs]
                for ev in world.EVs:
                    ev.pos = [104.0, 30.6]
                    ev.track_index = min(1, len(ev.track) - 1)
                    ev.wait_time_steps = 4
                    ev.total_wait_time_min = 20.
                world.current_step = 17
                world.reset_world()
                self.assert_aligned(world, 'direct_reset_after_motion', seed)
                self.assertEqual(world.current_step, 0)
                for ev, (track, destination, distance) in zip(world.EVs, routes):
                    self.assertEqual(tuple(tuple(p) for p in ev.track), track)
                    self.assertEqual(tuple(ev.destination), destination)
                    self.assertEqual(ev.total_distance, distance)
                    self.assertEqual(ev.pos, list(track[0]))
                    self.assertEqual(ev.track_index, 0)
                    self.assertEqual(ev.wait_time_steps, 0)
                    self.assertEqual(ev.total_wait_time_min, 0.)
                    from config import POWER_UNIT
                    self.assertEqual(ev.need_power, max(distance * POWER_UNIT - ev.remain, 0.))
                    self.assertIsNot(ev.pos, ev.track[0])
                first_reset = identities(world)
                world.reset_world()
                self.assertEqual(identities(world), first_reset)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--evidence', type=Path)
    options, rest = parser.parse_known_args()
    program = unittest.main(argv=[sys.argv[0], *rest], verbosity=2, exit=False)
    if options.evidence:
        options.evidence.write_text(json.dumps(dict(
            passed=program.result.wasSuccessful(), tests_run=program.result.testsRun,
            failures=len(program.result.failures), errors=len(program.result.errors),
            checks=EVIDENCE), indent=2) + '\n')
    sys.exit(not program.result.wasSuccessful())
