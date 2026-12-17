"""Rule evaluation: business metrics only; no observations or learning records."""
import argparse
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np

from . import bootstrap
from .environment import RuleEngine, initial_world_hash
import config as physics

REFERENCE = bootstrap.ROOT / 'experiments/xorsgcn_edge_geometry_v1/results/formal/config.json'
FIXED_SEEDS = tuple(range(4100, 4200))
METRICS = ('charge_success_rate', 'avg_ev_charging_delay_min', 'total_ev_charging_net_profit',
           'mcs_success_count', 'fcs_success_count', 'success_count', 'failure_count',
           'no_outcome_count', 'active_unresolved_count', 'normal_ev_count',
           'mcs_nonservice_movement_cost')


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def append_csv(path, rows):
    if not rows:
        return
    exists = path.exists()
    if exists:
        with path.open(newline='') as stream:
            if next(csv.reader(stream)) != list(rows[0]):
                raise ValueError('CSV schema changed')
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def reference_contract(path):
    saved = json.loads(path.read_text())
    if saved['model'] != 'xorsgcn' or saved['edge_coef'] != .01 or saved['max_steps'] != 200:
        raise ValueError('Expected the XORSGCN geometry lambda=0.01, 200-step reference')
    sources = {str(bootstrap.ROOT / rel): digest for rel, digest in saved['source_sha256'].items()}
    sources.update({str(p): sha256(p) for p in bootstrap.BASELINES.rglob('*.py')})
    for filename, digest in sources.items():
        if sha256(filename) != digest:
            raise ValueError('Source differs from the reference: ' + filename)
    dataset = Path(saved['dataset']['path'])
    if sha256(dataset) != saved['dataset']['sha256']:
        raise ValueError('Reference dataset changed')
    configured = (bootstrap.ROOT / 'demo' / physics.TRACK_DATA_PATH).resolve()
    if configured != dataset.resolve():
        raise ValueError('Simulator points at a different trajectory file')
    return saved, sources


def rollout(policy, seed, horizon):
    engine = RuleEngine(seed, horizon)
    world = engine.world
    scene_hash = initial_world_hash(world)
    started = time.perf_counter()
    while not engine.execute(engine.prepare(policy)):
        pass
    final, initial = engine.current, engine.initial
    providers = {kind: sum(e.is_charged and e.charge_provider_type == kind for e in world.EVs)
                 for kind in ('MCS', 'FCS')}
    if sum(providers.values()) != final['success_count']:
        raise RuntimeError('Provider success counts do not reconcile')
    if policy.name == 'static' and world.mcs_dispatch_movement_kwh != 0:
        raise RuntimeError('Static performed nonservice repositioning')
    return dict(policy=policy.name, scenario_seed=seed, steps=engine.step,
        initial_world_sha256=scene_hash, **final,
        initial_success_count=initial['success_count'], initial_failure_count=initial['failure_count'],
        mcs_success_count=providers['MCS'], fcs_success_count=providers['FCS'],
        active_unresolved_count=sum(e.is_active for e in world.EVs),
        normal_ev_count=sum(e.is_normal for e in world.EVs),
        rollout_seconds=time.perf_counter() - started)


def validate_scenes(seeds, horizon, purpose):
    if not seeds or len(seeds) != len(set(seeds)) or not 1 <= horizon <= 200:
        raise ValueError('Need unique seeds and a horizon in 1..200')
    if not set(seeds).issubset(FIXED_SEEDS):
        raise ValueError('All evaluations use the user-fixed scenes 4100..4199')
    if purpose == 'formal' and (tuple(seeds) != FIXED_SEEDS or horizon != 200):
        raise ValueError('Formal comparison requires all 100 scenes 4100..4199 in order, 200 steps each')


def main(policy_class, argv=None):
    parser = argparse.ArgumentParser(description=policy_class.__doc__)
    parser.add_argument('--reference-config', type=Path, default=REFERENCE)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--seed-start', type=int, default=FIXED_SEEDS[0])
    parser.add_argument('--scenario-count', type=int, default=len(FIXED_SEEDS))
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--purpose', choices=('formal', 'smoke', 'diagnostic'), default='formal')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    seeds = args.seeds if args.seeds is not None else list(range(args.seed_start, args.seed_start + args.scenario_count))
    try:
        validate_scenes(seeds, args.max_steps, args.purpose)
    except ValueError as error:
        parser.error(str(error))
    reference_path = args.reference_config.resolve()
    reference, sources = reference_contract(reference_path)
    reference_digest = sha256(reference_path)
    train_overlap = sorted(set(seeds) & set(range(reference['seed'], reference['seed'] + reference['episodes'])))
    validation_overlap = sorted(set(seeds) & set(range(reference['eval_seed'], reference['eval_seed'] + reference['eval_count'])))
    parent = bootstrap.BASELINES / policy_class.name / 'results'
    tag = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output = (args.output_dir or parent / f'{args.purpose}_seeds{seeds[0]}_{seeds[-1]}_{tag}').resolve()
    if not output.is_relative_to(parent.resolve()):
        parser.error('Results must stay inside this baseline\'s results directory')
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(policy=policy_class.name, purpose=args.purpose, started_at=now(),
        test_protocol='user_fixed_100_scenes_4100_4199_v1',
        seeds=seeds, max_steps=args.max_steps, top_k=physics.TOP_K_MCS_CANDIDATES,
        quasi_capacity=physics.TOP_K_MCS_CANDIDATES - 1,
        selection='always_Stay' if policy_class.name == 'static' else 'uniform_over_all_legal_actions_including_Stay',
        padding_is_selectable=False, high_controller='same fixed-High rules, phase clock and RechargeMatcher',
        recharge_threshold_kwh=40., recharge_safety_override=True,
        phase_clock='elapsed_environment_steps_including_busy_steps',
        random_uniform='numpy default_rng(SeedSequence([scenario_seed, step, mcs_id, 0])).random()',
        graph_construction=False, neural_forward=False, learning=False, auxiliary_loss_evaluated=False,
        observations_constructed=False, reward_computation=False, learning_records=False,
        reference_config=str(reference_path),
        reference_config_sha256=reference_digest, reference_edge_coef=reference['edge_coef'],
        reference_training_seed_overlap=train_overlap, reference_validation_seed_overlap=validation_overlap,
        dataset=reference['dataset'], source_sha256=sources,
        simulator=dict(num_ev=physics.NUM_EV, num_mcs=physics.NUM_MCS, num_fcs=physics.NUM_FCS,
                       slots_per_fcs=physics.FCS_SLOTS_PER_STATION, step_minutes=physics.STEP_DURATION_MIN,
                       communication_km=physics.COMM_RANGE, max_move_m=physics.MAX_MOVE_PER_STEP),
        success_definition='mean across scenes of matched/(matched+failed)',
        delay_definition='resolved EV wait_time_steps * STEP_DURATION_MIN',
        profit_definition='current total_ev_charging_net_profit; excludes FCS-to-MCS sales')
    write_json(output / 'manifest.json', manifest)
    rows = []
    for index, seed in enumerate(seeds, 1):
        row = rollout(policy_class(), seed, args.max_steps)
        append_csv(output / 'scenarios.csv', [row])
        rows.append(row)
        print(json.dumps(dict(policy=policy_class.name, completed=index, total=len(seeds), seed=seed,
            success=row['charge_success_rate'], net_profit=row['total_ev_charging_net_profit'])), flush=True)
    for filename, digest in sources.items():
        if sha256(filename) != digest:
            raise RuntimeError('Source changed during evaluation: ' + filename)
    if sha256(reference_path) != reference_digest or sha256(reference['dataset']['path']) != reference['dataset']['sha256']:
        raise RuntimeError('Reference config/dataset changed during evaluation')
    summary = dict(policy=policy_class.name, purpose=args.purpose, scenarios=len(rows), max_steps=args.max_steps)
    for key in METRICS:
        values = [r[key] for r in rows]
        summary[key] = float(np.mean(values))
        summary[key + '_std_across_scenarios'] = float(np.std(values, ddof=0))
    append_csv(output / 'summary.csv', [summary]); write_json(output / 'summary.json', summary)
    write_json(output / 'completed.json', dict(policy=policy_class.name, scenarios=len(rows),
        evaluations_complete=True, sources_unchanged=True, graph_construction=False, neural_forward=False,
        observations_constructed=False, reward_computation=False, learning_records=False,
        completed_at=now(), files_sha256={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}))
    print(json.dumps(dict(status='COMPLETE', output=str(output), summary=summary)), flush=True)
