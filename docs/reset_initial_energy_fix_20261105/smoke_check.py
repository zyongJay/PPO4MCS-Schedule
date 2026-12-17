"""Check real MFCSCN 200-step runs and reusable environment resets; no learning."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'demo'), str(ROOT)]
os.environ.setdefault('MPLCONFIGDIR', '/tmp/reset-initial-energy-smoke-mpl')
os.chdir(ROOT / 'demo')

from experiments.baselines.mfcscn.config import Config
from experiments.baselines.mfcscn.environment.engine import Environment
from experiments.baselines.mfcscn.environment.physics.world import World
from centralized_env import CentralizedDispatchEnv
from collect_v15_xorsgcn import XorSGCNEnv
from core import EV


def ev_state(world):
    return [(e.id, tuple(e.pos), e.remain, e.track_index, e.need_power, e.need_charge,
             e.fail_charge, e.is_charged, e.is_normal, e.wait_time_steps,
             e.total_wait_time_min, e.is_arrive, e.detour_dist_km) for e in world.EVs]


def main():
    rows = []
    for seed in (42, 4100, 4199):
        checked_calls = 0
        maximum_mismatch = 0
        original_match = World.match_and_get_neibor

        def checked_match(world):
            nonlocal checked_calls, maximum_mismatch
            checked_calls += 1
            for phase in ('before', 'after'):
                wrong = [e.id for e in world.EVs if not e.is_charged
                         and list(e.pos) != list(e.track[e.track_index])]
                maximum_mismatch = max(maximum_mismatch, len(wrong))
                assert not wrong, (seed, world.current_step, phase, wrong)
                if phase == 'before':
                    result = original_match(world)
            return result

        with patch.object(World, 'match_and_get_neibor', checked_match):
            env = Environment(seed, Config())
            initial_energy = [e.remain for e in env.world.EVs]
            assert initial_energy == [env.world._initial_ev_remain_kwh[e.id] for e in env.world.EVs]
            for _ in range(200):
                reward, done = env.step(np.zeros(len(env.mcss), dtype=np.int64))
                assert np.isfinite(reward)
            assert done and env.step_index == 200
        metrics = env.metrics()
        assert all(np.isfinite(v) for v in metrics.values())
        rows.append(dict(flow='MFCSCN independent physical Environment', seed=seed,
                         steps=env.step_index, policy='all MCS deployment choices=Stay',
                         match_calls=checked_calls, maximum_unmatched_EV_mismatch=maximum_mismatch,
                         initial_energy_restored=True, finite_metrics=True))
        print(json.dumps(rows[-1]), flush=True)

    for Env in (CentralizedDispatchEnv, XorSGCNEnv):
        env = Env(42)
        world = env.world
        initial = ev_state(world)
        env.reset()
        if Env is CentralizedDispatchEnv:
            for _ in range(3):
                mask = env.observe()['eligible_mask']
                env.step(np.where(mask, env.stay_action, -1).astype(np.int64))
        else:
            for _ in range(3):
                actions = []
                for entity in world.agents:
                    if isinstance(entity, EV):
                        point = entity.track[min(entity.track_index + 1, len(entity.track) - 1)]
                        actions.append(dict(target_pos=list(point)))
                    else:
                        actions.append(dict(mode='Wait', requested_mode='Wait', target_pos=list(entity.pos)))
                env.step(actions)
        assert world.current_step == 3
        env.reset()
        # Initial matching may populate service metadata. EV energy/route must
        # still be exactly the constructor's; centralized reset has no matching.
        assert [e.remain for e in world.EVs] == [r[2] for r in initial]
        assert all(e.pos == e.track[0] and e.track_index == 0 for e in world.EVs)
        assert world.current_step == 0
        if Env is CentralizedDispatchEnv:
            assert ev_state(world) == initial
        rows.append(dict(flow=Env.__name__, seed=42, reused_same_world=True,
                         advanced_steps_before_reset=3, initial_energy_restored=True,
                         track_mismatch_count=0))
        print(json.dumps(rows[-1]), flush=True)
    (HERE / 'smoke_results.json').write_text(json.dumps(dict(passed=True, checks=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
