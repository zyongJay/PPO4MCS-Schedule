"""Use the native PPO loop; record common initialization and physical reset proofs."""
import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

from common import HERE, PLAN, ROOT, RESULTS, now, sha, write, job_for, config_for, arguments, verify_sources
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-aggre', type=int, choices=(1, 3, 4), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--smoke', action='store_true'); parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    job = job_for(args.num_aggre); cfg = config_for(job, args.smoke, args.resume)
    output = Path(job[('cpu_smoke' if args.device == 'cpu' else 'gpu_smoke') if args.smoke else 'output']).resolve()
    assert output.is_relative_to(RESULTS)
    if not args.resume:
        assert not output.exists(), 'Refuse existing fresh-run output'
    verify_sources()
    import torch
    import numpy as np
    import pandas as pd
    from experiments.candidate_cross_channel_v1.num_aggre import train, runtime, inference
    from world import World
    torch.set_num_threads(1)
    assert asdict(replace(train.Config(), num_aggre=args.num_aggre)) == job['config']
    assert train.source_hashes() == PLAN['source_sha256']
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
                patch.object(pd, 'read_csv', side_effect=AssertionError('Second trajectory read')):
            original_reset(world)
        check(world); records.append(dict(event='reset', seed=world.seed_val, mismatches=0))

    original_save = train.base.save

    def save(agent, path, native_cfg, episode, index, selection, hashes):
        assert native_cfg.num_aggre == agent.num_aggre == args.num_aggre
        assert native_cfg.actor_lr == 3e-4 and native_cfg.critic_lr == 5e-4
        assert all(g['lr'] == lr for opt, lr in ((agent.actor_optimizer, 3e-4), (agent.critic_optimizer, 5e-4)) for g in opt.param_groups)
        if Path(path).name == 'initial_model.pt':
            common = {}
            for role, baseline_count in (('actor', 65221), ('critic', 82721)):
                module = getattr(agent, role); state = module.state_dict()
                assert len(module.graph_encoder.layers) == args.num_aggre
                assert sum(p.numel() for p in module.parameters()) == baseline_count+(args.num_aggre-2)*7168
                shared = state.keys() & reference[role].keys()
                assert all(torch.equal(state[key].detach().cpu(), reference[role][key]) for key in shared)
                missing = reference[role].keys()-state.keys(); extra = state.keys()-reference[role].keys()
                assert all(key.startswith('graph_encoder.layers.1.') for key in missing)
                assert all(key.startswith(('graph_encoder.layers.2.', 'graph_encoder.layers.3.')) for key in extra)
                opt = getattr(agent, role+'_optimizer')
                ids = [id(p) for g in opt.param_groups for p in g['params']]
                assert not opt.state and len(ids) == len(set(ids))
                assert set(ids) == {id(p) for p in module.parameters()}
                common[role] = dict(shared_tensors=len(shared), dropped_keys=sorted(missing), added_keys=sorted(extra),
                                    parameters=sum(p.numel() for p in module.parameters()))
            proofs.append(dict(all_common_weights_bit_identical_to_seed42_baseline=True, empty_optimizer_state=True,
                               active_parameter_coverage_exact=True, modules=common))
        original_save(agent, path, native_cfg, episode, index, selection, hashes)
        if Path(path).name == 'initial_model.pt':
            proof = dict(created_at=now(), num_aggre=args.num_aggre, actor_lr=3e-4, critic_lr=5e-4,
                         fresh_initialization_verified=True, smoke=args.smoke, initial_weights_proof=proofs[-1],
                         reference_initial_sha256=PLAN['reference_initial_sha256'], source_sha256=PLAN['source_sha256'],
                         wrapper_sha256=sha(__file__), common_sha256=sha(HERE/'common.py'),
                         context_pooling_layer=1, own_candidate_and_interaction_layer=args.num_aggre,
                         critic_layer=args.num_aggre, independent_layer_parameters=True)
            write(output/'num_aggre_experiment.json', proof)
            for name in ('run_training.py', 'common.py', 'plan.json', 'run_queue.py', 'preflight_all.py', 'launch.py'):
                dest = output/'source_snapshot/num_aggre_control'/name
                dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(HERE/name, dest)

    native_args = ['--device', args.device, '--output-dir', str(output), *arguments(cfg)]
    if args.resume:
        native_args += ['--resume', str(output/'checkpoints/latest_model.pt')]
    started = time.perf_counter()
    print('DEPTH_TRAINING '+json.dumps(dict(num_aggre=args.num_aggre, device=args.device, smoke=args.smoke,
                                          resume=args.resume, episodes=cfg['episodes'], output=str(output))), flush=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(train.base, 'save', save))
        if args.smoke:
            stack.enter_context(patch.object(World, 'init_world', init))
            stack.enter_context(patch.object(World, 'reset_world', reset))
        train.main(native_args)
    verify_sources()
    saved = json.loads((output/'config.json').read_text())
    assert all(saved[k] == v for k, v in cfg.items())
    assert saved['aggregation'] == job['aggregation'] and saved['source_sha256'] == PLAN['source_sha256']
    report = dict(finished_at=now(), num_aggre=args.num_aggre, device=args.device,
                  elapsed_seconds=time.perf_counter()-started, episodes=cfg['episodes'], resume=args.resume,
                  max_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if args.device == 'cuda' else 0.,
                  max_cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if args.device == 'cuda' else 0.)
    write(output/('resource_usage_resume.json' if args.resume else 'resource_usage.json'), report)
    if args.smoke:
        assert records
        assert args.resume or proofs
        with (output/'training_log.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == cfg['episodes']
        assert all(math.isfinite(float(r[k])) for r in rows for k in ('actor_loss', 'critic_loss'))
        payload = torch.load(output/'checkpoints/latest_model.pt', map_location='cpu', weights_only=False)
        loaded, meta = runtime.Agent.load(output/'checkpoints/latest_model.pt', 'cpu', optimizers=True)
        policy, _ = inference.InferenceAgent.load(output/'checkpoints/latest_model.pt')
        assert meta['episode'] == cfg['episodes'] and loaded.num_aggre == args.num_aggre
        assert len(policy.actor.graph_encoder.layers) == args.num_aggre
        assert loaded.actor_optimizer.state and loaded.critic_optimizer.state
        initial = torch.load(output/'checkpoints/initial_model.pt', map_location='cpu', weights_only=False)
        for role in ('actor', 'critic'):
            assert any(not torch.equal(value, initial[role][key]) for key, value in payload[role].items())
            for index in range(args.num_aggre):
                key = f'graph_encoder.layers.{index}.W_B.weight'
                assert not torch.equal(payload[role][key], initial[role][key]), (role, index)
            for key, value in getattr(loaded, role).state_dict().items():
                assert torch.equal(value, payload[role][key])
        # Exercise the repaired explicit-reset path too; training itself creates fresh Worlds.
        if not args.resume:
            world = World(123, verbose=False); before = {e.id:e.remain for e in world.EVs}
            world.reset_world(); assert before == {e.id:e.remain for e in world.EVs}
        report.update(passed=True, actual_actor_critic_updates=True, all_layers_updated=True,
                      saved_depth_reconstructed=True, training_and_inference_load=True,
                      initial_energy_and_track_preserved=True, world_checks=records,
                      wrapper_sha256=sha(__file__), common_sha256=sha(HERE/'common.py'),
                      source_sha256=PLAN['source_sha256'], smoke_weights_reused=False)
        suffix = '_resume' if args.resume else ''
        write(HERE/'preflight'/f"{job['key']}_{args.device}{suffix}.json", report)
        print('PREFLIGHT_PASSED '+str(args.num_aggre)+' '+args.device+suffix, flush=True)


if __name__ == '__main__':
    main()
