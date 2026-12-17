"""Frozen fixed-point latest policy, paired legacy MCS40/FCS5 scale evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parent
HERE = CODE.parents[1]
PROJECT = HERE.parents[2]
LEGACY = PROJECT / 'legacy_environment'
SHARED = LEGACY / 'extended_results/evaluation_v2'
MODEL = 'sa-madrl-m-original-fixedpoints'
MODEL_DIR = HERE / 'models' / MODEL
RUN = HERE / '_run/fixedpoints_extension'
EVS = tuple(range(300, 1101, 100))
SEEDS = list(range(4100, 4200))
PACKAGE = 'experiments.baselines.sa_madrl_m_original_fixedpoints'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_csv(path):
    import csv
    if not path.exists():
        return []
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, append=False):
    import csv
    if not rows:
        return
    exists = append and path.exists()
    with path.open('a' if append else 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def case(ev):
    return dict(model=MODEL, ev=ev, mcs=40, mean=40, std=16, wait=20, low=10)


def output(ev):
    return MODEL_DIR / ('ev' + str(ev))


def reference(ev):
    if ev == 700:
        return HERE.parent / 'ev700_mcs40_fcs5/models/Static'
    if ev < 700:
        return HERE.parent / 'ev300_700_mcs40_fcs5_gpu/models/Static' / ('ev' + str(ev))
    return HERE / 'models/Static' / ('ev' + str(ev))


def inputs():
    entry = json.loads((MODEL_DIR / 'checkpoint_manifest.json').read_text())
    cfg = json.loads(Path(entry['source_config']).read_text())
    files = {str(PROJECT / rel): value for rel, value in cfg['source_sha256'].items()}
    for path in [*sorted(CODE.glob('*.py')), MODEL_DIR / 'checkpoint_manifest.json',
                 Path(entry['source_config']), Path(entry['checkpoint']),
                 Path(entry['source_checkpoint']),
                 LEGACY / 'extended_results/xor_attention_candidate_cross_channel/mcs_extension/paired_world.py',
                 *sorted(SHARED.glob('*.py'))]:
        files[str(path)] = sha(path)
    files[cfg['dataset']['path']] = cfg['dataset']['sha256']
    for ev in EVS:
        for name in ('scenarios.csv', 'summary.json', 'manifest.json', 'completed.json'):
            path = reference(ev) / name
            files[str(path)] = sha(path)
    if sha(entry['checkpoint']) != entry['checkpoint_sha256'] or sha(entry['source_checkpoint']) != entry['checkpoint_sha256']:
        raise RuntimeError('Latest checkpoint copy differs from original')
    return dict(protected_sha256=files, checkpoint=entry)


def intact(record):
    return all(sha(path) == value for path, value in record['protected_sha256'].items())


def network_hash(network):
    h = hashlib.sha256()
    for key, value in sorted(network.state_dict().items()):
        h.update(key.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load(ev, device):
    # Bootstrap establishes legacy package paths before importing physics. Size
    # constants must be set BEFORE core/world and their from-config imports.
    sys.path.insert(0, str(PROJECT))
    from experiments.baselines.sa_madrl_m_original_fixedpoints import bootstrap
    bootstrap.verify_legacy()
    import config
    config.NUM_EV, config.NUM_MCS, config.NUM_FCS = ev, 40, 5
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest'); torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; do not silently change inference device')
        torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats()
    from experiments.baselines.sa_madrl_m_original_fixedpoints.agent import InferenceAgent
    from experiments.baselines.sa_madrl_m_original_fixedpoints.environment import Engine
    from experiments.baselines.sa_madrl_m_original_fixedpoints.train import source_hashes
    entry = json.loads((MODEL_DIR / 'checkpoint_manifest.json').read_text())
    cfg = json.loads(Path(entry['source_config']).read_text())
    if source_hashes() != cfg['source_sha256'] or sha(entry['checkpoint']) != entry['checkpoint_sha256']:
        raise RuntimeError('Frozen training source/checkpoint changed')
    agent, metadata = InferenceAgent.load(entry['checkpoint'], device)
    if metadata['episode'] != 1500 or metadata['source_sha256'] != cfg['source_sha256']:
        raise RuntimeError('Wrong latest checkpoint')
    agent.online.requires_grad_(False); agent.online.eval()
    if sum(p.numel() for p in agent.online.parameters()) != 521:
        raise RuntimeError('Fixed-point Q architecture changed')
    sys.path.insert(0, str(SHARED))
    spec = importlib.util.spec_from_file_location('fixedpoints_paired_world',
        LEGACY / 'extended_results/xor_attention_candidate_cross_channel/mcs_extension/paired_world.py')
    paired = importlib.util.module_from_spec(spec); spec.loader.exec_module(paired)
    generation = paired.install(40)
    from loaders import install_environment
    runtime = install_environment(case(ev))
    from detour import install
    install()
    return agent, Engine, generation, runtime, bootstrap


def collect(ev, agent, engine_class, seed, steps, device, references):
    import time
    from experiments.baselines.common.environment import initial_world_hash
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost
    from worker import metrics
    engine = engine_class(seed, 200)
    scene = initial_world_hash(engine.world)
    previous = references[seed]
    if (scene, engine.world.exogenous_sha256) != (previous['initial_world_sha256'], previous['exogenous_sha256']):
        raise RuntimeError('Initial world differs from existing MCS40 comparison')
    if (len(engine.world.EVs), len(engine.world.MCSs), len(engine.world.FCSs)) != (ev, 40, 5):
        raise RuntimeError('Wrong physical counts')
    before = time.perf_counter(); movement = MovementCost()
    legal_points, decisions = 0, 0
    for _ in range(steps):
        prepared = engine.prepare(agent, greedy=True)
        legal_points += sum(int(o.mask.sum()) for o in prepared.observations)
        decisions += len(prepared.observations)
        done = engine.execute(prepared); movement.observe(engine.world)
        if done:
            break
    if engine.step != steps or engine.reward_calls or hasattr(agent, 'target'):
        raise RuntimeError('Incomplete inference or training-only work occurred')
    values = metrics(engine.world, movement)
    n = values['detour_ev_count']
    return dict(model=MODEL, checkpoint_episode=1500, num_ev=ev, num_mcs=40, num_fcs=5,
        ev_energy_mean_kwh=40, ev_energy_std_kwh=16, low_power_threshold_kwh=10,
        maximum_matching_wait_min=20, scenario_seed=seed, steps=engine.step,
        initial_world_sha256=scene, exogenous_sha256=engine.world.exogenous_sha256,
        **values, inference_device=device, avg_mcs_movement_cost=values['mcs_cost']/40,
        legacy_avg_ev_detour_distance_km=values['legacy_ev_detour_total_km']/n if n else None,
        mean_legal_points=legal_points/max(decisions, 1), rollout_seconds=time.perf_counter()-before)


def completed(ev):
    d = output(ev)
    if not (d / 'completed.json').exists():
        return False
    marker = json.loads((d / 'completed.json').read_text())
    rows = read_csv(d / 'scenarios.csv')
    entry = json.loads((MODEL_DIR / 'checkpoint_manifest.json').read_text())
    return (marker['scenarios'] == 100 and marker['case'] == case(ev) and
            marker['checkpoint_sha256'] == entry['checkpoint_sha256'] and
            [int(r['scenario_seed']) for r in rows] == SEEDS and
            all(int(r['steps']) == 200 and r['inference_device'] == 'cuda:0' for r in rows))


def worker(ev, check=False, device='cuda:0'):
    protected = inputs()
    if not intact(protected):
        raise RuntimeError('Protected inputs differ')
    agent, engine, generation, runtime, bootstrap = load(ev, device)
    before = network_hash(agent.online)
    references = {int(r['scenario_seed']): r for r in read_csv(reference(ev) / 'scenarios.csv')}
    if list(references) != SEEDS:
        raise RuntimeError('Invalid reference seed sequence')
    if check:
        steps = 200 if ev == 1100 else 8
        row = collect(ev, agent, engine, 4100, steps, device, references)
        assert before == network_hash(agent.online) and intact(protected)
        import torch
        memory = {}
        if device.startswith('cuda'):
            torch.cuda.synchronize()
            memory = dict(peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        write_json(RUN / 'preflights' / ('ev' + str(ev) + '_' + device.replace(':', '') + '.json'),
            dict(passed=True, case=case(ev), row=row, steps=steps, source_sha256=protected,
                 imported_sources=bootstrap.assert_isolated(), weights_unchanged=True, **memory))
        print('PREFLIGHT_PASSED ev' + str(ev), flush=True)
        return
    d = output(ev); d.mkdir(parents=True, exist_ok=True)
    manifest = dict(case=case(ev), environment=bootstrap.ENVIRONMENT, device=device,
        seeds=SEEDS, max_steps=200, checkpoint=protected['checkpoint']['checkpoint'],
        checkpoint_sha256=protected['checkpoint']['checkpoint_sha256'], episode=1500,
        generation=generation, runtime=runtime, protected_inputs=protected,
        metric_version='business8_actual_position_service_detour_v3',
        greedy=True, target_forward=False, reward_computation=False, no_training=True,
        network_parameters=521, fixed_points=338, communication_range_km=3)
    if (d / 'manifest.json').exists():
        if json.loads((d / 'manifest.json').read_text()) != manifest:
            raise RuntimeError('Cannot resume changed inputs')
    else:
        write_json(d / 'manifest.json', manifest)
    rows = read_csv(d / 'scenarios.csv'); saved = {int(r['scenario_seed']): r for r in rows}
    if len(saved) != len(rows) or not set(saved).issubset(SEEDS):
        raise RuntimeError('Invalid persisted scene list')
    for row in rows:
        assert (row['model'], int(row['checkpoint_episode']), int(row['num_ev']),
                int(row['num_mcs']), int(row['num_fcs']), int(row['steps']), row['inference_device']) == (
                MODEL, 1500, ev, 40, 5, 200, device)
        assert row['initial_world_sha256'] == references[int(row['scenario_seed'])]['initial_world_sha256']
    errors = {}
    for attempt in (1, 2):
        for seed in SEEDS:
            if seed in saved:
                continue
            try:
                row = collect(ev, agent, engine, seed, 200, device, references)
                write_csv(d / 'scenarios.csv', [row], append=True); saved[seed] = row
                errors.pop(str(seed), None)
            except Exception as exc:
                errors[str(seed)] = dict(error=repr(exc), traceback=traceback.format_exc(), attempt=attempt)
                print('SCENE_FAILED ' + str(seed) + ' ' + repr(exc), flush=True)
            write_json(d / 'progress.json', dict(updated_at=now(), saved_scenarios=len(saved),
                       total_scenarios=100, errors=errors))
            if len(saved) % 10 == 0:
                print('SCENES_SAVED ' + str(len(saved)), flush=True)
        if not errors:
            break
    if len(saved) != 100:
        write_json(d / 'incomplete.json', dict(saved=len(saved), errors=errors))
        raise RuntimeError('Incomplete cell')
    assert before == network_hash(agent.online) and intact(protected)
    ordered = [saved[seed] for seed in SEEDS]
    write_csv(d / 'scenarios.csv', ordered)
    from worker import aggregate, NON_METRICS
    summary = dict(case=case(ev), **aggregate(ordered, [k for k in ordered[0]
                   if k not in {*NON_METRICS, 'inference_device'}]))
    write_json(d / 'summary.json', summary)
    write_csv(d / 'summary.csv', [{**case(ev), **{k: v for k, v in summary.items() if k != 'case'}}])
    write_json(d / 'imported_sources.json', bootstrap.assert_isolated())
    write_json(d / 'completed.json', dict(completed_at=now(), case=case(ev), scenarios=100,
        checkpoint_sha256=manifest['checkpoint_sha256'], weights_unchanged=True,
        protected_inputs_unchanged=True, paired_initial_worlds=True))
    (d / 'incomplete.json').unlink(missing_ok=True)
    print('CELL_COMPLETE ev' + str(ev), flush=True)


def execute(ev, check=False):
    if not check and completed(ev):
        return
    command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker', str(ev)]
    if check:
        command.append('--check')
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='0')
    name = 'ev' + str(ev) + ('_preflight' if check else '') + '.log'
    with (RUN / 'logs' / name).open('a') as stream:
        subprocess.run(command, cwd=PROJECT, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    if not check and not completed(ev):
        raise RuntimeError('Missing completion marker')


def coordinator():
    RUN.mkdir(parents=True, exist_ok=True); (RUN / 'logs').mkdir(exist_ok=True)
    lock = (RUN / '.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protected = inputs()
    if not intact(protected):
        raise RuntimeError('Source/weights/data changed')
    plan = dict(model=MODEL, ev_counts=EVS, mcs=40, fcs=5, seeds=SEEDS, max_steps=200,
                total_scenarios=900, inputs=protected, no_training=True, device='cuda:0')
    if (RUN / 'plan.json').exists():
        if json.loads((RUN / 'plan.json').read_text()) != json.loads(json.dumps(plan)):
            raise RuntimeError('Different recovery plan')
    else:
        write_json(RUN / 'plan.json', plan)
    for path, digest in protected['protected_sha256'].items():
        path = Path(path)
        if path.suffix == '.py' and path.is_relative_to(PROJECT):
            target = RUN / 'source_snapshot' / path.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert sha(target) == digest
            else:
                target.write_bytes(path.read_bytes())
    errors = {}

    def progress(phase):
        counts = {str(ev): len(read_csv(output(ev) / 'scenarios.csv')) for ev in EVS}
        write_json(RUN / 'progress.json', dict(updated_at=now(), phase=phase,
            completed_cells=sum(completed(ev) for ev in EVS), total_cells=9,
            saved_scenarios=sum(counts.values()), total_scenarios=900,
            scenarios_by_ev=counts, errors=errors))

    progress('preflight')
    # Largest cell validates a full trajectory and memory use before launching.
    for ev in reversed(EVS):
        execute(ev, check=True)
    import torch
    peak = max(json.loads(p.read_text())['peak_reserved_mib']
               for p in (RUN / 'preflights').glob('*_cuda0.json'))
    free, _ = torch.cuda.mem_get_info()
    workers = min(4, max(0, int((free/2**20 - 2048)/(peak + 1024))))
    if workers < 1:
        raise RuntimeError('Insufficient GPU memory')
    write_json(RUN / 'preflight_summary.json', dict(passed=True, cells=9,
        workers=workers, largest_peak_reserved_mib=peak, free_gpu_mib=free/2**20))
    progress('evaluation')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute, ev): ev for ev in reversed(EVS)}
        for future in as_completed(futures):
            ev = futures[future]
            try:
                future.result()
            except Exception as exc:
                errors[str(ev)] = repr(exc)
            progress('evaluation')
    if errors or not all(completed(ev) for ev in EVS):
        progress('incomplete')
        raise RuntimeError('Some cells incomplete; see per-cell logs')
    if not intact(protected):
        raise RuntimeError('Protected inputs changed')
    progress('plotting')
    subprocess.run([sys.executable, '-B', str(CODE / 'plot_comparison.py')], cwd=PROJECT, check=True)
    progress('complete')
    write_json(RUN / 'completed.json', dict(completed_at=now(), cells=9, scenarios=900,
        checkpoint_sha256=protected['checkpoint']['checkpoint_sha256'], plots_updated=True))
    print('EXTENSION_AND_PLOTS_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=int, choices=EVS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--device', default='cuda:0', choices=('cpu', 'cuda:0'))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.check, args.device)
    else:
        coordinator()
