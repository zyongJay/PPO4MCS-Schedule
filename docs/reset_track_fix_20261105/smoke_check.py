"""Exercise both physical flows for 200 steps; never update or save a model."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'demo'))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/reset-track-fix-smoke-mpl')
os.chdir(ROOT / 'demo')

from core import EV
from environment import MultiAgentEnv
from world import World


def actor_hash(agent):
    digest = hashlib.sha256()
    for module in (agent.actor, agent.critic):
        for name, value in module.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    results = []
    original_match = World.match_and_get_neibor
    checked_calls = 0
    maximum_mismatched = 0

    def check_routes(instance):
        nonlocal maximum_mismatched
        # Matched EVs legitimately leave the route to visit their charger.
        wrong = [e.id for e in instance.EVs if not e.is_charged
                 and list(e.pos) != list(e.track[e.track_index])]
        maximum_mismatched = max(maximum_mismatched, len(wrong))
        assert not wrong, f'Unmatched EVs off route at step {instance.current_step}: {wrong}'

    def checked_match(instance):
        nonlocal checked_calls
        checked_calls += 1
        check_routes(instance)
        result = original_match(instance)
        check_routes(instance)
        assert all(e.detour_dist_km >= -1e-8 for e in instance.EVs if e.is_charged)
        return result

    with patch.object(World, 'match_and_get_neibor', checked_match):
        with redirect_stdout(io.StringIO()):
            env = MultiAgentEnv(42)
            env.world.verbose = False
            env.reset()
            for _ in range(200):
                actions = []
                for entity in env.world.agents:
                    if isinstance(entity, EV):
                        point = entity.track[min(entity.track_index + 1, len(entity.track) - 1)]
                        actions.append(dict(target_pos=list(point)))
                    else:
                        actions.append(dict(mode='Wait', requested_mode='Wait', target_pos=list(entity.pos)))
                env.step(actions)
        assert env.world.current_step == 200
        results.append(dict(flow='demo.environment.MultiAgentEnv', seed=42, steps=200,
                            policy='EVs follow their routes; MCSs wait',
                            match_calls=checked_calls, maximum_unmatched_EV_mismatch=maximum_mismatched))
        print(json.dumps(results[-1]), flush=True)

        import torch
        from experiments.candidate_cross_channel_v1 import runtime, train
        torch.set_num_threads(1)
        torch.manual_seed(42)
        agent = runtime.Agent(device='cpu')
        before = actor_hash(agent)
        previous_calls = checked_calls
        row, buffer, credits, events = train.base.collect(
            agent, train.Config(), 1, greedy=True, seed=42)
        assert int(row['steps']) == 200
        assert abs(row['reward_reconcile_error']) < 1e-8
        assert abs(row['margin_reconcile_error']) < 1e-8
        assert actor_hash(agent) == before
        results.append(dict(flow='OURS actual training collector', seed=42, steps=200,
                            policy='freshly initialized cross-channel Actor, greedy CPU; no updates',
                            match_calls=checked_calls - previous_calls,
                            maximum_unmatched_EV_mismatch=maximum_mismatched,
                            reward_reconcile_error=row['reward_reconcile_error'],
                            margin_reconcile_error=row['margin_reconcile_error'],
                            actor_and_critic_unchanged=True, collected_decisions=len(buffer),
                            saved_or_trained_model=False))
        print(json.dumps(results[-1]), flush=True)
    (HERE / 'smoke_results.json').write_text(json.dumps(dict(passed=True, checks=results), indent=2) + '\n')


if __name__ == '__main__':
    main()
