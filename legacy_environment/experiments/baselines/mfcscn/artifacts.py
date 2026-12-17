"""Local run artifacts, provenance and protected seed partitions."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zoneinfo import ZoneInfo

import numpy as np

from .config import TEST_SEEDS, VALIDATION_SEEDS, VERSION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = HERE / 'results'
TRAINING_LOGS = ('training_log.csv', 'updates.csv', 'validation.csv', 'validation_scenarios.csv')


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def append_csv(path, row):
    path = Path(path)
    exists = path.exists()
    if exists:
        with path.open(newline='') as stream:
            if next(csv.reader(stream)) != list(row):
                raise ValueError('CSV column mismatch')
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def output_path(path):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(RESULTS.resolve()) or resolved == RESULTS.resolve():
        raise ValueError('Keep each run in its own mfcscn/results subdirectory')
    return resolved


def new_output(path):
    path = output_path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError('Refuse to overwrite an existing run: ' + str(path))
    path.mkdir(parents=True, exist_ok=True)
    return path


def training_seeds(seeds):
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError('Need unique nonnegative training seeds')
    if set(seeds).intersection((*TEST_SEEDS, *VALIDATION_SEEDS)):
        raise ValueError('Forecast/training may not use reserved validation or test seeds')


def source_hashes():
    paths = [p for p in HERE.rglob('*.py')
             if not {'results', '.deps', '__pycache__'}.intersection(p.relative_to(HERE).parts)]
    paths += [HERE / 'requirements.txt', HERE / 'environment/physics/PROVENANCE.json', HERE / 'train_all.sh']
    return {str(p.relative_to(HERE)): sha256(p) for p in sorted(paths)}


def forecast_source_hashes(hashes=None):
    """Identify the physical/statistical code that gives forecast columns meaning."""
    hashes = source_hashes() if hashes is None else hashes
    files = ('config.py', 'environment/engine.py', 'environment/matcher.py',
             'forecasting/collect.py', 'forecasting/statistics.py')
    selected = {key: digest for key, digest in hashes.items()
                if key in files or key.startswith('environment/physics/')}
    if not set(files).issubset(selected) or 'environment/physics/world.py' not in selected:
        raise ValueError('Missing forecast physical/statistical source provenance')
    return selected


def validate_forecast_sources(saved_hashes):
    if forecast_source_hashes(saved_hashes) != forecast_source_hashes():
        raise ValueError('Forecast physical/statistical source changed; regenerate forecast data and model')


def capture_logs(output):
    """Commit exactly the log bytes represented by an episode-boundary checkpoint."""
    result = {}
    for filename in TRAINING_LOGS:
        path = output / filename
        data = path.read_bytes() if path.exists() else b''
        result[filename] = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    return result


def restore_logs(output, committed):
    """Preserve and remove only uncommitted tails left by an interrupted episode.

    Validate every committed prefix before modifying anything. A damaged prefix
    cannot be repaired from a checkpoint and is never silently discarded.
    """
    if set(committed) != set(TRAINING_LOGS):
        raise ValueError('Checkpoint is missing committed log boundaries')
    changes = []
    for filename in TRAINING_LOGS:
        path = output / filename
        data = path.read_bytes() if path.exists() else b''
        size = committed[filename]['size']
        if (size < 0 or len(data) < size
                or hashlib.sha256(data[:size]).hexdigest() != committed[filename]['sha256']):
            raise ValueError('Committed checkpoint log prefix is missing or changed: ' + filename)
        if len(data) > size or (size == 0 and path.exists()):
            changes.append((path, data[:size]))
    if changes:
        parent = output / 'recovery'
        parent.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix='uncommitted_', dir=parent))
        for path, prefix in changes:
            shutil.copy2(path, backup / path.name)
            if prefix:
                temporary = path.with_suffix('.restore.tmp')
                temporary.write_bytes(prefix)
                temporary.replace(path)
            else:
                path.unlink()
        write_json(backup / 'recovery.json', dict(recovered_at=now(),
                   restored_files=[path.name for path, _ in changes], committed=committed))
        return backup
    return None


def snapshot_sources(output, hashes):
    for relative, digest in hashes.items():
        origin = HERE / relative
        if sha256(origin) != digest:
            raise RuntimeError('Source changed while snapshotting')
        target = output / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, target)


def dataset_identity():
    from .environment.physics.config import TRACK_DATA_PATH
    path = Path(TRACK_DATA_PATH)
    return dict(path=str(path), sha256=sha256(path))


def summarize(rows, keys):
    result = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('Non-finite metric: ' + key)
        result[key] = dict(mean=float(values.mean()), std=float(values.std(ddof=0)))
    return result


def contract():
    return dict(version=VERSION, method='MFCSCN-LPPO adapted',
        prediction='frozen LightGBM: past/current regional statistics -> W(t+forecast_horizon)',
        workload='(EV-occupied/reserved FCS slots + uniquely associated unmatched IEVs) / physical FCS capacity',
        queue='statistical nearest-FCS association at first observed unmatched IEV; does not constrain service',
        action='centralized factorized Stay + all FCS deployment targets; bounded physical movement',
        recharge='fixed 40kWh/safety controller plus original global RechargeMatcher; deployment reserves no slot',
        reward='negative population standard deviation of realized post-step station workload',
        rl='joint-action clipped PPO, global value, physical-step GAE; no local outcome reward or auxiliaries',
        additions='history6, horizon2, grid5x5, independent actor/critic MLP64x64, GAE0.95, PPO epochs10',
        test_seeds=list(TEST_SEEDS), validation_seeds=list(VALIDATION_SEEDS))
