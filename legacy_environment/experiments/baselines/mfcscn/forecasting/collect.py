"""Generate forecast labels on training scenes using three deployment policies."""
import argparse
import csv
from dataclasses import replace
import json
import time

import numpy as np

from ..artifacts import (RESULTS, append_csv, contract, dataset_identity, new_output,
                         now, output_path, sha256, snapshot_sources, source_hashes,
                         training_seeds, validate_forecast_sources, write_json)
from ..config import Config, VERSION
from ..environment.engine import Environment
from .statistics import StationStatistics

BEHAVIORS = ('stay', 'random_fcs', 'greedy_pressure')


def collection_config(seed, count, max_steps):
    if count < 2:
        raise ValueError('Need at least two scenes for disjoint forecast fit/holdout')
    return replace(Config(), seed=seed, episodes=count, max_steps=max_steps).validate()


def validate_manifest(output, config, seeds, dataset=None):
    """The atomic manifest commits complete scene shards, independently of CSV tails."""
    manifest = json.loads((output / 'manifest.json').read_text())
    if manifest['version'] != VERSION or manifest['seeds'] != seeds or manifest['config'] != config.asdict():
        raise ValueError('Collection configuration/version/seeds changed')
    if manifest['dataset'] != (dataset or dataset_identity()):
        raise ValueError('Collection trajectory data changed')
    validate_forecast_sources(manifest['source_sha256'])
    rows = manifest['shards']
    if len(rows) > len(seeds) or [r['scenario_seed'] for r in rows] != seeds[:len(rows)]:
        raise ValueError('Forecast scene commits are not a unique ordered seed prefix')
    if rows and manifest['feature_names'] != StationStatistics(config.history_steps, config.grid_size).feature_names:
        raise ValueError('Collection feature schema changed')
    for index, row in enumerate(rows):
        expected = f'shards/seed_{seeds[index]}.npz'
        path = (output / expected).resolve()
        if (row['file'] != expected or not path.is_relative_to(output.resolve())
                or row['behavior'] != BEHAVIORS[index % len(BEHAVIORS)]
                or not path.is_file() or sha256(path) != row['sha256']):
            raise ValueError('Committed forecast shard is missing or changed: ' + expected)
    return manifest


def rebuild_scene_csv(output, rows):
    """Repair interrupted CSV appends from the authoritative scene manifest."""
    path = output / 'scenes.csv'
    if not rows:
        path.unlink(missing_ok=True)
        return
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def behavior_action(env, behavior, rng):
    mask = env.action_mask()
    choices = np.zeros(len(mask), np.int64)
    for i, row in enumerate(mask):
        legal = np.flatnonzero(row)
        if behavior == 'random_fcs':
            choices[i] = rng.choice(legal)
        elif behavior == 'greedy_pressure':
            stations = legal[legal != 0]
            if len(stations):
                choices[i] = max(stations, key=lambda a: (env.snapshot.workload[a - 1], -a))
        elif behavior != 'stay':
            raise ValueError('Unknown collection behavior')
    return choices


def collect_scene(seed, config, behavior):
    env = Environment(seed, config)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7601]))
    features, loads, steps = [], [], []
    while True:
        features.append(env.statistics.features(config.max_steps))
        loads.append(env.snapshot.workload.astype(np.float32))
        steps.append(env.step_index)
        if env.done:
            break
        env.step(behavior_action(env, behavior, rng))
    lead = config.forecast_horizon
    n = len(features) - lead
    return dict(x=np.concatenate(features[:n]), y=np.concatenate(loads[lead:]),
                persistence=np.concatenate(loads[:n]),
                origin_step=np.repeat(np.asarray(steps[:n], np.int32), len(env.fcss)),
                target_step=np.repeat(np.asarray(steps[lead:], np.int32), len(env.fcss)),
                station_id=np.tile(np.asarray([f.id for f in env.fcss], np.int32), n)), env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=str, default=str(RESULTS / 'forecast_data'))
    parser.add_argument('--seed-start', type=int, default=42)
    parser.add_argument('--scenario-count', type=int, default=1500)
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.scenario_count))
    training_seeds(seeds)
    cfg = collection_config(args.seed_start, args.scenario_count, args.max_steps)
    output = output_path(args.output_dir)
    if args.resume:
        manifest = validate_manifest(output, cfg, seeds)
        rebuild_scene_csv(output, manifest['shards'])
    else:
        output = new_output(output)
        hashes = source_hashes()
        snapshot_sources(output, hashes)
        manifest = dict(version=VERSION, started_at=now(), config=cfg.asdict(), seeds=seeds,
                        behaviors=list(BEHAVIORS), dataset=dataset_identity(), contract=contract(),
                        source_sha256=hashes, feature_names=None, shards=[])
        write_json(output / 'manifest.json', manifest)
    shards = output / 'shards'
    shards.mkdir(exist_ok=True)
    for index in range(len(manifest['shards']), len(seeds)):
        seed = seeds[index]
        started = time.perf_counter()
        behavior = BEHAVIORS[index % len(BEHAVIORS)]
        arrays, env = collect_scene(seed, cfg, behavior)
        target = shards / f'seed_{seed}.npz'
        temporary = target.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(target)
        row = dict(scenario_seed=seed, behavior=behavior, rows=len(arrays['y']),
                   file=str(target.relative_to(output)), sha256=sha256(target),
                   initial_world_sha256=env.initial_hash, seconds=time.perf_counter() - started)
        manifest['feature_names'] = env.statistics.feature_names
        manifest['shards'].append(row)
        write_json(output / 'manifest.json', manifest)
        append_csv(output / 'scenes.csv', row)
        print('FORECAST_DATA', index + 1, '/', len(seeds), 'seed', seed, flush=True)
    write_json(output / 'completed.json', dict(completed_at=now(), scenes=len(seeds)))


if __name__ == '__main__':
    main()
