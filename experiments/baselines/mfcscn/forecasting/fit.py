"""Fit the paper's 100-tree LightGBM on a scenario-disjoint training partition."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .model import lightgbm
from ..artifacts import (RESULTS, contract, dataset_identity, new_output, now, sha256,
                         forecast_source_hashes, output_path, snapshot_sources, source_hashes,
                         training_seeds, validate_forecast_sources, write_json)
from ..config import VERSION


def load_partition(directory, manifest, seeds):
    all_x, all_y, all_p = [], [], []
    for row in manifest['shards']:
        if row['scenario_seed'] not in seeds:
            continue
        path = (directory / row['file']).resolve()
        if not path.is_relative_to(directory.resolve()) or sha256(path) != row['sha256']:
            raise ValueError('Forecast shard path/hash mismatch')
        with np.load(path, allow_pickle=False) as data:
            x, y, baseline = data['x'], data['y'], data['persistence']
            if x.shape != (len(y), len(manifest['feature_names'])) or baseline.shape != y.shape:
                raise ValueError('Forecast shard schema mismatch')
            if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(baseline).all() or (y < 0).any():
                raise ValueError('Invalid forecast samples')
            if not np.all(data['target_step'] - data['origin_step'] == manifest['config']['forecast_horizon']):
                raise ValueError('Noncausal/incorrect label alignment')
            all_x.append(x.copy()); all_y.append(y.copy()); all_p.append(baseline.copy())
    if not all_x:
        raise ValueError('Empty forecast partition')
    return np.concatenate(all_x), np.concatenate(all_y), np.concatenate(all_p)


def errors(prediction, actual):
    return dict(mae=float(np.abs(prediction - actual).mean()),
                rmse=float(np.sqrt(np.square(prediction - actual).mean())))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=RESULTS / 'forecast_data')
    parser.add_argument('--output-dir', type=Path, default=RESULTS / 'forecaster')
    parser.add_argument('--holdout-fraction', type=float, default=.2)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    if not 0 < args.holdout_fraction < 1 or args.threads < 1:
        raise ValueError('Invalid holdout/thread config')
    output = output_path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Refuse to overwrite an existing predictor: ' + str(output))
    directory = args.data_dir.resolve()
    manifest = json.loads((directory / 'manifest.json').read_text())
    if not (directory / 'completed.json').is_file() or manifest['version'] != VERSION:
        raise ValueError('Incomplete/incompatible forecast dataset')
    seeds = sorted(manifest['seeds'])
    training_seeds(seeds)
    if sorted(r['scenario_seed'] for r in manifest['shards']) != seeds:
        raise ValueError('Incomplete or duplicate forecast scenes')
    if manifest['dataset']['sha256'] != dataset_identity()['sha256']:
        raise ValueError('Trajectory data changed')
    validate_forecast_sources(manifest['source_sha256'])
    split = max(1, min(len(seeds) - 1, int(len(seeds) * (1 - args.holdout_fraction))))
    fit_seeds, holdout_seeds = seeds[:split], seeds[split:]
    x, y, _ = load_partition(directory, manifest, set(fit_seeds))
    vx, vy, vp = load_partition(directory, manifest, set(holdout_seeds))
    lgb = lightgbm()
    params = dict(objective='regression_l2', learning_rate=.1, max_depth=5, num_leaves=31,
                  min_data_in_leaf=20, verbosity=-1, seed=42, deterministic=True,
                  force_col_wise=True, num_threads=args.threads)
    model = lgb.train(params, lgb.Dataset(x, label=y, feature_name=manifest['feature_names']), num_boost_round=100)
    prediction = np.maximum(model.predict(vx, num_threads=args.threads), 0.)
    output = new_output(output)
    hashes = source_hashes()
    snapshot_sources(output, hashes)
    model.save_model(str(output / 'lightgbm.txt'))
    np.savez_compressed(output / 'holdout_predictions.npz', actual=vy, predicted=prediction, persistence=vp)
    metadata = dict(version=VERSION, created_at=now(), config=manifest['config'],
        feature_names=manifest['feature_names'], all_data_seeds=seeds,
        fit_seeds=fit_seeds, holdout_seeds=holdout_seeds, fit_rows=len(y), holdout_rows=len(vy),
        parameters=params, num_trees=model.num_trees(), requested_boost_rounds=100,
        collection_seconds=sum(row['seconds'] for row in manifest['shards']),
        fit_pipeline_seconds=time.perf_counter() - started,
        validation=errors(prediction, vy), persistence=errors(vp, vy),
        model_sha256=sha256(output / 'lightgbm.txt'), dataset=manifest['dataset'],
        data_manifest_sha256=sha256(directory / 'manifest.json'),
        source_sha256=hashes, forecast_semantics_sha256=forecast_source_hashes(manifest['source_sha256']),
        lightgbm_version=lgb.__version__, contract=contract())
    write_json(output / 'metadata.json', metadata)
    write_json(output / 'completed.json', dict(completed_at=now(), model_sha256=metadata['model_sha256']))
    print(json.dumps(dict(output=str(output), validation=metadata['validation'],
                          persistence=metadata['persistence']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
