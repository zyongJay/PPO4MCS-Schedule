"""Read-only reproduction of EV route/reset inconsistency; no policy rollout.

Run with PPO_v10/.venv/bin/python -B <this file>. Only audit artifacts beside
this script are written. Simulator, dataset, checkpoints and saved results are
hashed and read, never patched on disk. Runtime tracing observes row selection.
"""
import ast
import csv
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'demo'))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/reset-track-audit-mpl')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.chdir(ROOT / 'demo')

import numpy as np
import pandas as pd
import core
import world


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def capture_constructed_rows(World, seed):
    """Observe the CSV row at each append without changing source or state."""
    code = World.init_world.__code__
    lines, start = inspect.getsourcelines(World.init_world)
    append_line = start + next(i for i, line in enumerate(lines)
                               if 'self.EVs.append(ev)' in line)
    rows = []

    def trace(frame, event, arg):
        if frame.f_code is code:
            if event == 'line' and frame.f_lineno == append_line:
                rows.append(int(frame.f_locals['index']))
            return trace
        return None

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        instance = World(seed, verbose=False)
    finally:
        sys.settrace(previous)
    assert len(rows) == len(instance.EVs)
    return instance, rows


def gap_km(ev, distance=core.euclidean_distance):
    return distance(*ev.pos, *ev.track[ev.track_index]) / 1000.


def inspect_world(World, label, seed):
    instance, init_rows = capture_constructed_rows(World, seed)
    table = pd.read_csv(world.TRACK_DATA_PATH)
    shuffled = table.index.tolist()
    random.Random(seed).shuffle(shuffled)
    initial = [(list(e.pos), e.total_distance, [list(p) for p in e.track],
                list(e.destination)) for e in instance.EVs]
    pre_gaps = [gap_km(e) for e in instance.EVs]
    instance.reset_world()
    rows = []
    for idx, (ev, init_row) in enumerate(zip(instance.EVs, init_rows)):
        reset_row = int(shuffled[idx])
        reset_data = table.loc[reset_row]
        assert ev.pos == [float(reset_data['lng']), float(reset_data['lat'])]
        assert ev.track == initial[idx][2]
        assert ev.total_distance == initial[idx][1]
        assert ev.destination == initial[idx][3]
        assert ev.track_index == 0
        assert ev.need_power == max(ev.total_distance * world.POWER_UNIT - ev.remain, 0.)
        rows.append(dict(world=label, seed=seed, ev_id=ev.id,
                         init_csv_row=init_row, reset_csv_row=reset_row,
                         row_mismatch=init_row != reset_row,
                         pre_reset_gap_km=pre_gaps[idx],
                         post_reset_gap_km=gap_km(ev),
                         retained_total_distance_km=float(ev.total_distance),
                         reset_row_total_distance_km=float(reset_data['distance']),
                         need_power_kwh=float(ev.need_power),
                         position=list(ev.pos), retained_track_start=ev.track[0]))
    gaps = [r['post_reset_gap_km'] for r in rows]
    summary = dict(world=label, seed=seed, ev_count=len(rows),
                   init_position_track_mismatch_count=sum(x > 1e-8 for x in pre_gaps),
                   init_reset_csv_row_mismatch_count=sum(r['row_mismatch'] for r in rows),
                   reset_position_track_mismatch_count=sum(x > 1e-8 for x in gaps),
                   mean_reset_gap_km=statistics.fmean(gaps), max_reset_gap_km=max(gaps),
                   track_destination_and_total_distance_unchanged=True)
    return summary, rows


def history_evidence():
    result = []
    for commit in ('ef0052d', '8ef562d'):
        target = HERE / 'historical_source' / commit
        target.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in ('world.py', 'core.py', 'environment.py', 'train.py'):
            source = subprocess.check_output(['git', '-C', str(ROOT), 'show',
                                              f'{commit}:demo/{name}'])
            (target / name).write_bytes(source)
            hashes[name] = hashlib.sha256(source).hexdigest()
        world_source = (target / 'world.py').read_text()
        reset_source = next(node for node in ast.walk(ast.parse(world_source))
                            if isinstance(node, ast.FunctionDef) and node.name == 'reset_world')
        result.append(dict(commit=commit, source_sha256=hashes,
                           init_filters_rows="if remain - row['distance'] * POWER_UNIT >= 0:" in world_source,
                           reset_uses_unfiltered_prefix='index = shuffled_indices[idx]' in ast.get_source_segment(world_source, reset_source),
                           reset_calls_EV_reset='ev.reset(' in ast.get_source_segment(world_source, reset_source),
                           training_calls_env_reset='env.reset()' in (target / 'train.py').read_text()))
    return result


def main():
    protected_paths = [ROOT / p for p in ('demo/world.py', 'demo/core.py',
                        'demo/matching.py', 'demo/environment.py',
                        'experiments/local_outcome_v1/lo_env.py',
                        'experiments/baselines/mfcscn/environment/physics/world.py')]
    dataset = (ROOT / 'demo' / world.TRACK_DATA_PATH).resolve()
    protected_paths.append(dataset)
    protected = {str(p.relative_to(ROOT)): sha(p) for p in protected_paths}
    all_rows, summaries = [], []
    mfc_world = importlib.import_module('experiments.baselines.mfcscn.environment.physics.world')
    for label, World in [('demo.World', world.World), ('MFCSCN.physics.World', mfc_world.World)]:
        for seed in (42, 4100, 4199):
            summary, rows = inspect_world(World, label, seed)
            summaries.append(summary)
            all_rows.extend(rows)
            print(json.dumps(summary), flush=True)

    # Current demo adapters all inherit the same physical World/reset path.
    # Probe these before experiment bootstraps introduce other modules named train.
    sys.path.insert(0, str(ROOT / 'demo'))
    adapters = []
    for module, cls in [('environment', 'MultiAgentEnv'), ('train_v11', 'V11MultiAgentEnv'),
                        ('train_v12', 'V12MultiAgentEnv'), ('train_v13', 'V13MultiAgentEnv'),
                        ('train_v14', 'V14MultiAgentEnv'), ('train_v15', 'V15MultiAgentEnv')]:
        Env = getattr(importlib.import_module(module), cls)
        env = Env(42)
        env.world.verbose = False
        env.reset()
        adapters.append(dict(module=module, cls=cls, world_source=inspect.getfile(type(env.world)),
                             mismatched_EV_count=sum(gap_km(e) > 1e-8 for e in env.world.EVs)))

    # Instantiate the real current training engine, with no agent or PPO call.
    import experiments.candidate_cross_channel_v1.train as training
    from lo_env import Engine
    from lo_reward import RewardConfig
    engine = Engine(42, 200, RewardConfig())
    engine_proof = dict(cross_channel_collect_module=training.base.collect.__module__,
                        collector_engine_module=training.base.collect.__globals__['Engine'].__module__,
                        world_source=inspect.getfile(type(engine.world)),
                        reset_position_track_mismatch_count=sum(gap_km(e) > 1e-8 for e in engine.world.EVs),
                        matched_during_reset=sum(e.is_charged for e in engine.world.EVs))

    # Verify exact trained sources for every registered learned comparison policy.
    registry = json.loads((ROOT / 'extended_results/compared_models_checkpoints/manifest.json').read_text())
    trained_sources = []
    for entry in registry['checkpoints']:
        cfg = json.loads(Path(entry['source_config']).read_text())
        paths = {rel: digest for rel, digest in cfg['source_sha256'].items()
                 if rel in protected or rel.endswith('physics/core.py') or rel.endswith('physics/matching.py')}
        trained_sources.append(dict(model=entry['display_name'], source_config=entry['source_config'],
                                   source_sha256=paths,
                                   all_selected_sources_match=all(sha(ROOT / rel) == digest
                                                                 for rel, digest in paths.items())))

    native = ROOT / 'extended_results/xor_attention_candidate_cross_channel/metrics_v2/cells/ev300_mcs10_mean40_std16_wait20_low10/scenarios.csv'
    if not native.exists():
        native = ROOT / str(native.relative_to(ROOT)).replace('xor_attention_candidate_cross_channel',
                                                              'xor_attention_candidate_supply_demand')
    with native.open() as stream:
        saved = list(csv.DictReader(stream))
    saved_metrics = dict(scenes=len(saved),
        scenes_with_negative_legacy_detour=sum(float(r['legacy_detour_negative_count']) > 0 for r in saved),
        negative_legacy_EV_matches=sum(int(float(r['legacy_detour_negative_count'])) for r in saved),
        legacy_scene_equal_mean_km=statistics.fmean(float(r['legacy_ev_detour_total_km']) / float(r['detour_ev_count']) for r in saved),
        actual_position_scene_equal_mean_km=statistics.fmean(float(r['avg_ev_detour_distance_km']) for r in saved),
        source=str(native.relative_to(ROOT)), source_sha256=sha(native))

    assert all(sha(ROOT / rel) == digest for rel, digest in protected.items())
    write_csv(HERE / 'per_EV_reset_evidence.csv', all_rows)
    result = dict(seeds=[42, 4100, 4199], world_reproductions=summaries,
                  current_cross_channel_training_engine=engine_proof,
                  current_demo_adapters=adapters, registered_training_sources=trained_sources,
                  historical_git_evidence=history_evidence(), saved_native100_detour=saved_metrics,
                  protected_inputs_sha256=protected, protected_inputs_unchanged=True,
                  no_training_or_policy_rollout=True,
                  historical_limit='v10-v15 result configs do not save exact source hashes; Git confirms the defect in both era snapshots, not a byte-exact reconstruction of every historical run')
    (HERE / 'evidence.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print('ENGINE', json.dumps(engine_proof), flush=True)
    print('ADAPTERS', json.dumps(adapters), flush=True)
    print('NATIVE100', json.dumps(saved_metrics), flush=True)


if __name__ == '__main__':
    main()
