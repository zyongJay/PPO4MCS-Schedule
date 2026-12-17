"""Run old checkpoints in the restored old simulator, in a fresh interpreter."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
CODE = ROOT / 'extended_results/evaluation_v2'
REGISTRY = PROJECT / 'extended_results/compared_models_checkpoints/manifest.json'
MODELS = ('XORSGAT', 'gat-mappo', 'handcrafted(4prior)', 'MFCSCN',
          'sa-madrl-m', 'gat-d3qn-original', 'Greedy-gap', 'Static')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n')


def verify_inputs():
    manifest = json.loads((ROOT / 'restoration_manifest.json').read_text())
    changed = []
    # Simulator/model sources must remain byte-identical to the old snapshot.
    native = {rel: record for rel, record in manifest['restored_files'].items()
              if rel.startswith(('demo/', 'experiments/'))}
    for rel, record in native.items():
        if sha(ROOT / rel) != record['sha256']:
            changed.append(rel)
    if changed:
        raise ValueError('Restored native source changed: ' + repr(changed))
    registry = json.loads(REGISTRY.read_text())
    counts = {}
    datasets = {}
    for entry in registry['checkpoints']:
        cfg_path = Path(entry['source_config'])
        cfg = json.loads(cfg_path.read_text())
        for rel, digest in cfg['source_sha256'].items():
            if sha(ROOT / rel) != digest:
                raise ValueError('Old training-source mismatch: ' + rel)
        if sha(entry['checkpoint']) != entry['checkpoint_sha256']:
            raise ValueError('Old registry checkpoint changed: ' + entry['display_name'])
        for name, digest in entry.get('forecaster_sha256', {}).items():
            if sha(Path(entry['forecaster_directory']) / name) != digest:
                raise ValueError('Frozen MFCSCN forecaster changed: ' + name)
        dataset = cfg.get('dataset', {})
        if dataset.get('path') and dataset.get('sha256'):
            datasets[dataset['path']] = dataset['sha256']
        counts[entry['display_name']] = len(cfg['source_sha256'])
    for path, digest in datasets.items():
        if sha(path) != digest:
            raise ValueError('Trajectory data changed: ' + path)
    adapted = 'extended_results/evaluation_v2/protocol.py'
    # Only the collector's output destination is adapted; native code is intact.
    for rel, record in manifest['restored_files'].items():
        expected = (manifest['adapted_files'][rel]['sha256']
                    if rel == adapted else record['sha256'])
        if sha(ROOT / rel) != expected:
            raise ValueError('Restored input changed: ' + rel)
    return dict(native_source_files=len(native), original_training_sources=counts,
                all_old_checkpoint_hashes_verified=True,
                frozen_forecaster_hashes_verified=True, datasets=datasets,
                registry_sha256=sha(REGISTRY),
                native_source_sha256={rel: record['sha256'] for rel, record in native.items()},
                evaluator_source_sha256={str(p.relative_to(ROOT)): sha(p)
                    for p in [Path(__file__), *sorted(CODE.glob('*.py'))]})


def imported_sources():
    result = {}
    for name, module in sorted(sys.modules.items()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.is_relative_to(ROOT):
            rel = str(path.relative_to(ROOT))
            if path.suffix == '.py':
                result[name] = rel
        elif path.is_relative_to(PROJECT):
            rel = path.relative_to(PROJECT)
            # LightGBM is a third-party package, shared through the restored
            # MFCSCN .deps link; it is not current simulator/model source.
            dependency = PROJECT / 'experiments/baselines/mfcscn/.deps'
            if path.is_relative_to(dependency):
                result[name] = 'shared_dependency:' + str(path)
                continue
            if rel.parts[0] in ('demo', 'experiments', 'extended_results'):
                raise ValueError('Imported current project code: ' + str(path))
    return result


def seeds(text):
    result = []
    for item in text.split(','):
        bounds = item.split('-')
        result.extend(range(int(bounds[0]), int(bounds[1]) + 1)
                      if len(bounds) == 2 else [int(item)])
    if not result or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError('Use unique seeds, e.g. 4100 or 4100-4199')
    return result


def historical_check(c, row, required):
    parent = {'XORSGAT': 'xor_attention_candidate_cross_channel'}.get(c['model'], c['model'])
    case_key = (f'ev{c["ev"]}_mcs{c["mcs"]}_mean{c["mean"]}_std{c["std"]}'
                f'_wait{c["wait"]}_low{c["low"]}')
    reference = PROJECT / 'extended_results' / parent / 'metrics_v2/cells' / case_key / 'scenarios.csv'
    if not reference.exists():
        if required:
            raise ValueError('No historical scene reference: ' + str(reference))
        return dict(available=False)
    with reference.open(newline='') as stream:
        old = next((r for r in csv.DictReader(stream)
                    if int(r['scenario_seed']) == row['scenario_seed']), None)
    if old is None:
        if required:
            raise ValueError('Seed missing in historical reference')
        return dict(available=False)
    if row['initial_world_sha256'] != old['initial_world_sha256']:
        raise ValueError('Historical initial state differs')
    checked = []
    excluded = {'rollout_seconds'}
    for name, value in old.items():
        if name not in row or name in excluded or value == '' or row[name] is None:
            continue
        try:
            expected = float(value)
        except ValueError:
            continue
        if not math.isclose(float(row[name]), expected, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f'Historical value differs: {name}: {row[name]} != {expected}')
        checked.append(name)
    return dict(available=True, initial_world_identical=True, tolerance=1e-8,
                compared_fields=checked, reference=str(reference), reference_sha256=sha(reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, default='XORSGAT')
    parser.add_argument('--seeds', type=seeds, default=[4100])
    parser.add_argument('--ev', type=int, default=300)
    parser.add_argument('--mcs', type=int, default=10)
    parser.add_argument('--mean', type=int, default=40)
    parser.add_argument('--std', type=int, default=16)
    parser.add_argument('--wait', type=int, default=20)
    parser.add_argument('--low', type=int, default=10)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--require-history', action='store_true')
    args = parser.parse_args()
    if args.ev < 1 or args.mcs < 10 or args.std < 0 or args.wait < 5 or args.wait % 5:
        parser.error('Require EV>0, MCS>=10, std>=0 and positive wait divisible by 5')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    integrity = verify_inputs()
    if args.verify_only:
        print(json.dumps({k: v for k, v in integrity.items()
                          if not k.endswith('source_sha256')}, ensure_ascii=False))
        return
    out = args.output.resolve() if args.output else ROOT / 'results' / (stamp() + '_' + args.model)
    # Resolve before native bootstrap changes cwd. Never append to historical data.
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(CODE))
    import protocol
    from loaders import load, install_environment
    from detour import install
    from worker import collect
    c = dict(model=args.model, ev=args.ev, mcs=args.mcs, mean=args.mean,
             std=args.std, wait=args.wait, low=args.low)
    if args.model == 'Static':
        _, _, _, generation = load({**c, 'model': 'Greedy-gap'})
        from experiments.baselines.static.policy import StaticPolicy
        from experiments.baselines.common.environment import RuleEngine
        agent, engine, episode = StaticPolicy(), RuleEngine, None
    else:
        agent, engine, episode, generation = load(c)
    runtime = install_environment(c)
    install()
    entry = protocol.ENTRIES.get(args.model, {})
    manifest = dict(environment='legacy_before_reset_fix', case=c, seeds=args.seeds,
                    max_steps=200, device='cpu', greedy=True,
                    checkpoint=entry.get('checkpoint'), checkpoint_sha256=entry.get('checkpoint_sha256'),
                    checkpoint_episode=episode, generation=generation, runtime=runtime,
                    integrity=integrity, output=str(out),
                    metrics='8 business metrics plus actual-position and legacy EV detours')
    write_json(out / 'manifest.json', manifest)
    rows, checks = [], []
    for seed in args.seeds:
        row = collect(c, agent, engine, episode, seed, 200, [], None)
        row['avg_mcs_movement_cost'] = row['mcs_cost'] / args.mcs
        count = row['detour_ev_count']
        row['legacy_avg_ev_detour_distance_km'] = row['legacy_ev_detour_total_km'] / count if count else None
        check = historical_check(c, row, args.require_history)
        rows.append(row)
        checks.append(dict(seed=seed, **check))
        with (out / 'scenarios.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        print(json.dumps(dict(seed=seed, completed=len(rows), total=len(args.seeds),
                              historical_parity=check.get('available', False))), flush=True)
    metrics = ('charge_success_rate', 'total_ev_charging_net_profit', 'avg_fcs_idle_time_min',
               'avg_mcs_idle_time_min', 'avg_mcs_movement_cost', 'avg_mcs_ev_charging_revenue',
               'avg_ev_detour_distance_km', 'avg_ev_charging_delay_min',
               'legacy_avg_ev_detour_distance_km')
    summary = dict(model=args.model, checkpoint_episode=episode, scenarios=len(rows))
    for name in metrics:
        values = [r[name] for r in rows if r[name] is not None]
        summary[name] = sum(values) / len(values) if values else None
    write_json(out / 'summary.json', summary)
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader(); writer.writerow(summary)
    write_json(out / 'history_parity.json', checks)
    write_json(out / 'imported_sources.json', imported_sources())
    if verify_inputs() != integrity:
        raise ValueError('Restored source or input changed during evaluation')
    write_json(out / 'completed.json', dict(completed_at=stamp(), scenarios=len(rows),
                all_sources_and_checkpoints_unchanged=True,
                historical_parity_scenarios=sum(x['available'] for x in checks)))
    print('COMPLETED ' + str(out), flush=True)


if __name__ == '__main__':
    main()
