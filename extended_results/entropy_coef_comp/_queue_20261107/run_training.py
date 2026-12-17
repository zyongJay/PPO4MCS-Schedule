"""Native XORSGAT, with only entropy_coef changed and output scoped to this experiment."""
import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from common import HERE, PLAN, ROOT, RESULTS, now, sha, write, job_for, config_for, arguments, verify_sources
from advisory import make_verifier
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--entropy-coef', type=float, choices=(.1, .05, .005, .001), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--smoke', action='store_true'); parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(); assert not (args.smoke and args.resume)
    job = job_for(args.entropy_coef); cfg = config_for(job, args.smoke)
    output = Path(job[('cpu_smoke' if args.device == 'cpu' else 'gpu_smoke') if args.smoke else 'output']).resolve()
    assert output.is_relative_to(RESULTS.resolve())
    if not args.resume:
        assert not output.exists(), 'Refuse existing fresh-run output'
    verify_sources()
    import torch
    import numpy as np
    import pandas as pd
    from experiments.candidate_cross_channel_v1 import train, runtime, inference
    from experiments.candidate_supply_demand_v1 import ppo
    from world import World
    expected = replace(train.Config(), entropy_coef=args.entropy_coef)
    assert asdict(expected) == job['config']; train.validate_config(expected)
    assert train.source_hashes() == PLAN['source_sha256']
    torch.set_num_threads(1)
    if args.device == 'cuda':
        assert torch.cuda.is_available()
    reference = torch.load(PLAN['reference_initial_checkpoint'], map_location='cpu', weights_only=False)
    records = []; proofs = []
    original_init, original_reset = World.init_world, World.reset_world

    def check(world):
        assert len(world.EVs) == 300
        assert all(e.pos == e.track[0] and e.track_index == 0 and e.remain == world._initial_ev_remain_kwh[e.id] for e in world.EVs)

    def init(world):
        original_init(world); check(world)
        records.append(dict(event='init', seed=world.seed_val, mismatches=0))

    def reset(world):
        with patch.object(np.random, 'normal', side_effect=AssertionError('Second EV energy sampling')), \
                patch.object(pd, 'read_csv', side_effect=AssertionError('Second CSV read')):
            original_reset(world)
        check(world); records.append(dict(event='reset', seed=world.seed_val, mismatches=0))

    provenance = dict(created_at=now(), entropy_coef=args.entropy_coef, actor_lr=.0003, critic_lr=.0005,
                      layers=2, smoke=args.smoke, fresh_initialization_verified=False,
                      replay_check_enforcement=PLAN['replay_check_enforcement'],
                      replay_authorization='Earlier user instruction: 不管它，继续续训',
                      native_entry='experiments.candidate_cross_channel_v1.train.main',
                      native_source_sha256=PLAN['source_sha256'], control_source_sha256=PLAN['control_source_sha256'],
                      reference_initial_sha256=PLAN['reference_initial_sha256'],
                      wrapper_sha256=sha(__file__), common_sha256=sha(HERE/'common.py'),
                      fresh_seed42=True, baseline_entropy_coef=.01)
    if args.resume:
        provenance = json.loads((output/'entropy_coef_experiment.json').read_text())
        assert provenance['entropy_coef'] == args.entropy_coef and provenance['fresh_initialization_verified']
    original_save = train.base.save

    def save(agent, path, native_cfg, episode, index, selection, hashes):
        assert native_cfg.entropy_coef == args.entropy_coef
        assert native_cfg.actor_lr == .0003 and native_cfg.critic_lr == .0005
        for role, lr in (('actor', .0003), ('critic', .0005)):
            assert all(g['lr'] == lr for g in getattr(agent, role+'_optimizer').param_groups)
        if Path(path).name == 'initial_model.pt':
            for role in ('actor', 'critic'):
                state = getattr(agent, role).state_dict()
                assert state.keys() == reference[role].keys()
                assert all(torch.equal(value.detach().cpu(), reference[role][key]) for key, value in state.items())
            assert not agent.actor_optimizer.state and not agent.critic_optimizer.state
            proofs.append(dict(episode=episode, actor_critic_bit_identical_to_seed42_reference=True,
                               empty_optimizer_state=True, no_checkpoint_weights_reused=True))
            provenance.update(fresh_initialization_verified=True, initial_weights_proof=proofs[-1])
        agent_save = agent.save
        def with_provenance(destination, metadata):
            return agent_save(destination, dict(metadata, entropy_coef_experiment=provenance))
        with patch.object(agent, 'save', with_provenance):
            original_save(agent, path, native_cfg, episode, index, selection, hashes)
        if Path(path).name == 'initial_model.pt':
            write(output/'entropy_coef_experiment.json', provenance)
            write(output/'replay_check_policy.json', dict(enforcement=PLAN['replay_check_enforcement'],
                  finite_loss_gradient_checks_unchanged=True, advisory_sha256=sha(HERE/'advisory.py')))
            for name in ('run_training.py', 'common.py', 'plan.json', 'advisory.py', 'run_queue.py', 'preflight_all.py', 'launch.py'):
                dest = output/'source_snapshot/entropy_coef_control'/name
                dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(HERE/name, dest)

    native_args = ['--device', args.device, '--output-dir', str(output), *arguments(cfg)]
    if args.resume:
        native_args += ['--resume', str(output/'checkpoints/latest_model.pt')]
    print('ENTROPY_TRAINING '+json.dumps(dict(entropy_coef=args.entropy_coef, device=args.device, smoke=args.smoke,
                                            resume=args.resume, output=str(output), episodes=cfg['episodes'])), flush=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(runtime, 'OUTPUT', RESULTS))
        stack.enter_context(patch.object(train.base, 'save', save))
        stack.enter_context(patch.object(ppo, 'verify_numeric_replay', make_verifier(
            ppo, output/'numeric_replay_advisory.jsonl', 'entropy_coef_comp')))
        if args.smoke:
            stack.enter_context(patch.object(World, 'init_world', init))
            stack.enter_context(patch.object(World, 'reset_world', reset))
        train.main(native_args)
    verify_sources()
    saved = json.loads((output/'config.json').read_text())
    assert all(saved[k] == v for k, v in cfg.items())
    assert saved['aggregation'] == PLAN['aggregation'] and saved['dataset'] == PLAN['dataset']
    assert saved['source_sha256'] == PLAN['source_sha256']
    if args.smoke:
        assert proofs and records
        with (output/'training_log.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 2
        for row in rows:
            assert all(math.isfinite(float(row[k])) for k in ('actor_loss', 'critic_loss', 'entropy', 'actor_total_loss'))
            target = float(row['actor_loss'])-args.entropy_coef*float(row['entropy'])
            assert abs(float(row['actor_total_loss'])-target) < 1e-6
        loaded, meta = runtime.Agent.load(output/'checkpoints/latest_model.pt', 'cpu', optimizers=True)
        policy, _ = inference.InferenceAgent.load(output/'checkpoints/latest_model.pt')
        assert meta['episode'] == 2 and meta['config']['entropy_coef'] == args.entropy_coef
        assert loaded.actor_optimizer.state and loaded.critic_optimizer.state
        assert meta['entropy_coef_experiment']['replay_check_enforcement'] == PLAN['replay_check_enforcement']
        assert sum(p.numel() for p in loaded.actor.parameters()) == 65221
        assert sum(p.numel() for p in loaded.critic.parameters()) == 82721
        for role in ('actor', 'critic'):
            assert any(not torch.equal(value, reference[role][key]) for key, value in getattr(loaded, role).state_dict().items())
        assert len(policy.actor.graph_encoder.layers) == 2
        # The reset entry also restores the first accepted energy without sampling again.
        with patch.object(World, 'init_world', init), patch.object(World, 'reset_world', reset):
            world = World(123, verbose=False); world.reset_world()
        report = dict(passed=True, checked_at=now(), entropy_coef=args.entropy_coef, device=args.device,
                      output=str(output), episodes=2, steps=16, actual_actor_and_critic_updates=True,
                      saved_and_loaded=True, actor_total_loss_entropy_formula_verified=True,
                      fresh_seed42_weights_equal_reference=True, initial_energy_and_tracks_preserved=True,
                      world_checks=records, source_sha256=PLAN['source_sha256'],
                      wrapper_sha256=sha(__file__), common_sha256=sha(HERE/'common.py'),
                      replay_check_enforcement=PLAN['replay_check_enforcement'], smoke_weights_reused=False)
        write(HERE/'preflight'/f"{job['key']}_{args.device}.json", report)
        print('PREFLIGHT_PASSED '+str(args.entropy_coef)+' '+args.device, flush=True)


if __name__ == '__main__':
    main()
