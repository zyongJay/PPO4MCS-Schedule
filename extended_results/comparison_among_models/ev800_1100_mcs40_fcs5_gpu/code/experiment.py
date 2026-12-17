"""Supplement old-environment MCS40 comparisons at EV800/900/1000/1100."""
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
HERE = Path(__file__).resolve().parent.parent
PROJECT = HERE.parents[2]
LEGACY = PROJECT / 'legacy_environment'
SHARED = LEGACY / 'extended_results/evaluation_v2'
RUN = HERE / '_run'
EVS = (800, 900, 1000, 1100)
MODELS = ('XORSGAT', 'gat-mappo', 'handcrafted(4prior)', 'Static',
          'MFCSCN', 'sa-madrl-m', 'gat-d3qn-original', 'Greedy-gap')
RULES = ('Static', 'Greedy-gap')
sys.path.insert(0, str(LEGACY))
sys.path.insert(0, str(SHARED))
from protocol import case, key, now, sha, read_csv, write_csv, write_json, ENTRIES, SEEDS


def inputs():
    spec = importlib.util.spec_from_file_location('legacy_input_verifier', LEGACY / 'evaluate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    verified = module.verify_inputs()
    files = {str(LEGACY / p): h for p, h in verified['native_source_sha256'].items()}
    files.update({str(LEGACY / p): h for p, h in verified['evaluator_source_sha256'].items()})
    for p in [LEGACY / 'restoration_manifest.json', *sorted((HERE / 'code').glob('*.py'))]:
        files[str(p)] = sha(p)
    for entry in ENTRIES.values():
        files[entry['checkpoint']] = entry['checkpoint_sha256']
        files[entry['source_config']] = sha(entry['source_config'])
        for name, digest in entry.get('forecaster_sha256', {}).items():
            files[str(Path(entry['forecaster_directory']) / name)] = digest
    files.update(verified['datasets'])
    # Historical points are read-only inputs to the final extended comparison.
    for ev in (300, 400, 500, 600, 700):
        for model in MODELS:
            d = previous_output(model, ev)
            for name in ('scenarios.csv', 'summary.json', 'manifest.json', 'completed.json'):
                files[str(d / name)] = sha(d / name)
    return dict(verification=verified, protected_sha256=files)


def intact(record):
    return all(sha(p) == digest for p, digest in record['protected_sha256'].items())


def cases():
    # Largest graph first: every model's resource check precedes smaller cases.
    return [case(model=m, ev=n, mcs=40) for n in reversed(EVS) for m in MODELS]


def output(c):
    return HERE / 'models' / c['model'] / ('ev' + str(c['ev']))


def previous_output(model, ev):
    if ev == 700:
        return HERE.parent / 'ev700_mcs40_fcs5/models' / model
    return HERE.parent / 'ev300_700_mcs40_fcs5_gpu/models' / model / ('ev' + str(ev))


def preflight_path(c):
    return RUN / 'preflights' / (c['model'] + '_' + key(c) + '.json')


def device(c):
    return 'cpu' if c['model'] in RULES else 'cuda:0'


def native_imports():
    result = {}
    for name, module in sorted(sys.modules.items()):
        value = getattr(module, '__file__', None)
        if not value:
            continue
        path = Path(value).resolve()
        if path.is_relative_to(LEGACY) and path.suffix == '.py':
            result[name] = str(path.relative_to(LEGACY))
        elif path.is_relative_to(PROJECT):
            rel = path.relative_to(PROJECT)
            deps = PROJECT / 'experiments/baselines/mfcscn/.deps'
            if rel.parts[0] in ('demo', 'experiments') and not path.is_relative_to(deps):
                raise ValueError('Current simulator/model source imported: ' + str(path))
    for name in ('world', 'core', 'matching', 'config', 'lo_env'):
        if name not in result:
            raise ValueError('Missing restored native module: ' + name)
    return result


def network_hash(network):
    if network is None:
        return None
    digest = hashlib.sha256()
    for name, value in sorted(network.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load(c, force_cpu=False):
    from loaders import load as native_load, install_environment
    from detour import install
    agent, engine, episode, generation = native_load(
        {**c, 'model': 'Greedy-gap'} if c['model'] == 'Static' else c)
    if c['model'] == 'Static':
        from experiments.baselines.static.policy import StaticPolicy
        from experiments.baselines.common.environment import RuleEngine
        agent, engine, episode = StaticPolicy(), RuleEngine, None
    network = None
    if c['model'] not in RULES:
        import torch
        network = getattr(agent, 'actor' if hasattr(agent, 'actor') else 'online')
        if not force_cpu:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA required for learned policies')
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.cuda.set_device(0)
            before = network_hash(network)
            network.to('cuda:0'); agent.device = torch.device('cuda:0')
            assert all(p.device == agent.device for p in network.parameters())
            assert all(p.device == agent.device for p in network.buffers())
            assert network_hash(network) == before
            torch.cuda.reset_peak_memory_stats()
        network.requires_grad_(False); network.eval()
    runtime = install_environment(c)
    install()
    native_imports()
    return agent, engine, episode, generation, runtime, network


def collect(c, agent, engine, episode, seed, steps):
    from worker import collect as native_collect
    row = native_collect(c, agent, engine, episode, seed, steps, [], None)
    row['inference_device'] = device(c)
    row['avg_mcs_movement_cost'] = row['mcs_cost'] / c['mcs']
    n = row['detour_ev_count']
    row['legacy_avg_ev_detour_distance_km'] = row['legacy_ev_detour_total_km'] / n if n else None
    if (row['num_ev'], row['num_mcs'], row['num_fcs']) != (c['ev'], 40, 5):
        raise ValueError('Wrong physical counts')
    return row


def old_contract():
    """Reproduce one complete old CPU EV700/MCS40 scene before new tests."""
    c = case(model='XORSGAT', ev=700, mcs=40)
    agent, engine, episode, _, _, network = load(c, force_cpu=True)
    before = network_hash(network)
    row = collect(c, agent, engine, episode, 4100, 200)
    path = HERE.parent / 'ev700_mcs40_fcs5/models/XORSGAT/scenarios.csv'
    old = next(r for r in read_csv(path) if int(r['scenario_seed']) == 4100)
    assert old['initial_world_sha256'] == row['initial_world_sha256']
    checked = []
    for name, value in old.items():
        if name not in row or name == 'rollout_seconds' or value in ('', None):
            continue
        try:
            expected = float(value)
        except ValueError:
            continue
        assert math.isclose(float(row[name]), expected, rel_tol=0, abs_tol=1e-8), name
        checked.append(name)
    assert network_hash(network) == before
    write_json(RUN / 'old_environment_contract.json', dict(passed=True, tested_at=now(),
        seed=4100, ev=700, mcs=40, fcs=5, steps=200, inference_device='cpu',
        initial_state_identical=True, numeric_fields_checked=checked,
        reference=str(path), reference_sha256=sha(path), native_imports=native_imports()))
    print('OLD_ENVIRONMENT_CONTRACT_PASSED', flush=True)


def completed(c):
    d = output(c)
    if not (d / 'completed.json').exists():
        return False
    done = json.loads((d / 'completed.json').read_text())
    rows = read_csv(d / 'scenarios.csv')
    return (done['case'] == c and done['scenarios'] == 100
            and done['checkpoint_sha256'] == ENTRIES.get(c['model'], {}).get('checkpoint_sha256')
            and [int(r['scenario_seed']) for r in rows] == SEEDS
            and all(int(r['steps']) == 200 and r['inference_device'] == device(c) for r in rows))


def worker(c, check=False):
    expected_inputs = json.loads((RUN / 'plan.json').read_text())['inputs']
    if not intact(expected_inputs):
        raise ValueError('Protected source/checkpoint/data changed')
    agent, engine, episode, generation, runtime, network = load(c)
    before = network_hash(network)
    if check:
        steps = 200 if c['ev'] == max(EVS) else 8
        row = collect(c, agent, engine, episode, 4100, steps)
        assert network_hash(network) == before
        report = dict(passed=True, tested_at=now(), case=c, steps=steps, row=row,
                      model_weights_unchanged=True, device=device(c), native_imports=native_imports())
        if network is not None:
            import torch
            torch.cuda.synchronize()
            report.update(peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        write_json(preflight_path(c), report)
        print('PREFLIGHT_PASSED ' + c['model'] + ' ev' + str(c['ev']), flush=True)
        return
    d = output(c); d.mkdir(parents=True, exist_ok=True)
    configuration = dict(environment='legacy_before_reset_fix', case=c, device=device(c),
        seeds=SEEDS, max_steps=200, checkpoint=ENTRIES.get(c['model'], {}).get('checkpoint'),
        checkpoint_sha256=ENTRIES.get(c['model'], {}).get('checkpoint_sha256'),
        episode=episode, generation=generation, runtime=runtime,
        frontend_sha256=sha(__file__), inputs=expected_inputs,
        network_parameters=sum(p.numel() for p in network.parameters()) if network is not None else 0,
        greedy=True, tf32=False, raw_training_normalization_preserved=True)
    manifest_path = d / 'manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != configuration:
            raise ValueError('Cannot resume different checkpoint/source/protocol')
    else:
        write_json(manifest_path, configuration)
    rows = read_csv(d / 'scenarios.csv') if (d / 'scenarios.csv').exists() else []
    by_seed = {int(r['scenario_seed']): r for r in rows}
    if len(by_seed) != len(rows) or not set(by_seed).issubset(SEEDS):
        raise ValueError('Invalid persisted scene seeds')
    for row in rows:
        assert (int(row['num_ev']), int(row['num_mcs']), int(row['steps'])) == (c['ev'], 40, 200)
        assert row['model'] == c['model'] and row['inference_device'] == device(c)
    errors = {}
    for attempt in (1, 2):
        for seed in SEEDS:
            if seed in by_seed:
                continue
            try:
                row = collect(c, agent, engine, episode, seed, 200)
                write_csv(d / 'scenarios.csv', [row], append=True)
                by_seed[seed] = row; errors.pop(str(seed), None)
            except Exception as exc:
                errors[str(seed)] = dict(error=repr(exc), attempt=attempt, traceback=traceback.format_exc())
                print('SCENE_FAILED ' + str(seed) + ' ' + repr(exc), flush=True)
            write_json(d / 'progress.json', dict(updated_at=now(), saved_scenarios=len(by_seed),
                total_scenarios=100, errors=errors))
            if len(by_seed) % 10 == 0:
                print('SCENES_SAVED ' + str(len(by_seed)), flush=True)
        if not errors:
            break
    if len(by_seed) != 100:
        write_json(d / 'incomplete.json', dict(saved=len(by_seed), errors=errors))
        raise RuntimeError('Incomplete cell; other cells continue')
    assert network_hash(network) == before
    assert intact(expected_inputs)
    ordered = [by_seed[s] for s in SEEDS]
    write_csv(d / 'scenarios.csv', ordered)
    from worker import aggregate, NON_METRICS
    excluded = {*NON_METRICS, 'inference_device'}
    summary = dict(case=c, **aggregate(ordered, [k for k in ordered[0] if k not in excluded]))
    write_json(d / 'summary.json', summary)
    write_csv(d / 'summary.csv', [{**c, **{k: v for k, v in summary.items() if k != 'case'}}])
    write_json(d / 'imported_sources.json', native_imports())
    write_json(d / 'completed.json', dict(completed_at=now(), case=c, scenarios=100,
        checkpoint_sha256=configuration['checkpoint_sha256'], weights_unchanged=True,
        protected_inputs_unchanged=True))
    (d / 'incomplete.json').unlink(missing_ok=True)
    print('CELL_COMPLETED ' + c['model'] + ' ev' + str(c['ev']), flush=True)


def execute(c, check=False):
    if not check and completed(c):
        return
    name = c['model'] + '_ev' + str(c['ev']) + ('.preflight' if check else '')
    command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()),
               '--worker', c['model'], '--ev', str(c['ev'])]
    if check:
        command.append('--check')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', CUDA_VISIBLE_DEVICES='0')
    with (RUN / 'logs' / (name + '.log')).open('a') as stream:
        subprocess.run(command, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if not check and not completed(c):
        raise RuntimeError('Missing completion marker')


def coordinator():
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / 'logs').mkdir(exist_ok=True)
    (RUN / 'preflights').mkdir(exist_ok=True)
    lock = (RUN / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protected = inputs()
    plan = dict(created_at=now(), inputs=protected, models=MODELS, ev_counts=EVS,
                num_mcs=40, num_fcs=5, seeds=SEEDS, max_steps=200,
                total_new_scenarios=3200, cases=cases(), environment='legacy_before_reset_fix',
                automatic_monitor=False, no_training=True,
                learned_policy_device='cuda:0', simulation_and_rule_device='cpu')
    if (RUN / 'plan.json').exists():
        previous = json.loads((RUN / 'plan.json').read_text())
        assert previous['inputs'] == protected and previous['cases'] == cases()
    else:
        write_json(RUN / 'plan.json', plan)
    for path, digest in protected['protected_sha256'].items():
        p = Path(path)
        if p.suffix == '.py' and p.is_relative_to(PROJECT):
            target = RUN / 'source_snapshot' / p.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert sha(target) == digest
            else:
                target.write_bytes(p.read_bytes())
    errors = {}

    def progress(phase):
        counts = {c['model'] + '_ev' + str(c['ev']):
                  len(read_csv(output(c) / 'scenarios.csv')) if (output(c) / 'scenarios.csv').exists() else 0
                  for c in cases()}
        write_json(RUN / 'progress.json', dict(updated_at=now(), phase=phase,
            preflight_cells=sum(preflight_path(c).exists() for c in cases()),
            completed_cells=sum(completed(c) for c in cases()), total_cells=32,
            saved_scenarios=sum(counts.values()), total_scenarios=3200,
            scenes_by_cell=counts, errors=errors))

    progress('old_environment_contract')
    subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--old-contract'],
                   cwd=PROJECT, check=True)
    progress('preflight')
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(execute, c, True): c for c in cases()}
        for future in as_completed(futures):
            c = futures[future]
            try:
                future.result()
            except Exception as exc:
                errors[c['model'] + '_ev' + str(c['ev'])] = repr(exc)
            progress('preflight')
    reports = [json.loads(preflight_path(c).read_text()) for c in cases() if preflight_path(c).exists()]
    paired = all(len({(r['row']['initial_world_sha256'], r['row']['exogenous_sha256'])
                       for r in reports if r['case']['ev'] == ev}) == 1 for ev in EVS)
    if errors or len(reports) != 32 or not paired or not intact(protected):
        raise RuntimeError('Preflight failed; inspect per-cell logs and progress.json')
    import torch
    free, total = torch.cuda.mem_get_info()
    largest = max(r.get('peak_reserved_mib', 0) for r in reports)
    workers = min(4, max(0, int((free / 2**20 - 2048) / (largest + 1024))))
    if workers < 1:
        raise RuntimeError('Insufficient free GPU memory after preflight')
    write_json(RUN / 'preflight_summary.json', dict(passed=True, completed_at=now(),
        reports=32, paired_initial_worlds=True, largest_peak_reserved_mib=largest,
        free_mib=free/2**20, total_mib=total/2**20, formal_workers=workers,
        old_cpu_ev700_contract_passed=True, full200_steps_at_ev1100=True))
    pending = cases()
    progress('testing')
    for attempt in (1, 2):
        failed = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(execute, c): c for c in pending}
            for future in as_completed(futures):
                c = futures[future]; label = c['model'] + '_ev' + str(c['ev'])
                try:
                    future.result(); errors.pop(label, None)
                except Exception as exc:
                    failed.append(c); errors[label] = dict(error=repr(exc), attempt=attempt)
                progress('testing')
        pending = failed
        if not pending:
            break
    if not all(completed(c) for c in cases()) or not intact(protected):
        raise RuntimeError('Incomplete cells or changed inputs; successful scene rows retained')
    subprocess.run([sys.executable, '-B', str(HERE / 'code/plot_results.py')], cwd=PROJECT, check=True)
    write_json(RUN / 'completed.json', dict(completed_at=now(), cells=32, scenarios=3200,
        inputs_unchanged=True, all_8_metrics=True, both_detour_definitions=True,
        combined_with_previous_ev300_700=True))
    progress('completed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=MODELS)
    parser.add_argument('--ev', type=int, choices=EVS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--old-contract', action='store_true')
    args = parser.parse_args()
    if args.old_contract:
        old_contract()
    elif args.worker:
        if args.ev is None:
            parser.error('--worker requires --ev')
        worker(case(model=args.worker, ev=args.ev, mcs=40), args.check)
    else:
        try:
            coordinator()
        except Exception as exc:
            write_json(RUN / 'incomplete.json', dict(failed_at=now(), error=repr(exc),
                traceback=traceback.format_exc()))
            raise
