"""Model-local cross-size evaluation contract; no training-source changes."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = 'xor_attention_candidate_cross_channel'
EPISODE = 880
CHECKPOINT_SHA256 = 'ae1bd31787f4fd5aba4af9e2d9b135bb10c9f9c523f4f8bf17cc3682efd7d5a8'
RUN = ROOT / 'experiments/candidate_cross_channel_v1/results/xor_attention'
CHECKPOINT = RUN / 'checkpoints/best_model.pt'
REFERENCE = RUN / 'evaluations/best_latest_seeds4100_4199_20261102/best'
SEEDS = list(range(4100, 4200))
EV_COUNTS = (100, 200, 300, 400, 500, 600, 700)
TRAIN_COUNTS = dict(mcs=10, fcs=5, ev=300)
HORIZON = 200


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, append=False):
    path = Path(path)
    exists = path.exists() and append
    if exists:
        with path.open(newline='') as stream:
            if next(csv.reader(stream)) != list(rows[0]):
                raise ValueError('CSV schema mismatch')
    with path.open('a' if append else 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def directory(evs, mcss=10, fcss=5):
    return HERE / f'result_{fcss}_{mcss}_{evs}'


def verify_sources():
    config = json.loads((RUN / 'config.json').read_text())
    historical = json.loads((REFERENCE / 'manifest.json').read_text())
    if config['model'] != MODEL:
        raise ValueError('This model-local evaluator requires ' + MODEL)
    if historical['checkpoint_episode'] != EPISODE or historical['seeds'] != SEEDS:
        raise ValueError('Wrong historical checkpoint or fixed scenarios')
    if sha(CHECKPOINT) != historical['checkpoint_sha256'] or sha(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError('Best checkpoint changed')
    for relative, digest in config['source_sha256'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Shared source changed: ' + relative)
    if sha(config['dataset']['path']) != config['dataset']['sha256']:
        raise ValueError('Trajectory dataset changed')
    if config['max_steps'] != HORIZON or config['raw_feature_mask'] != 'none':
        raise ValueError('Wrong training protocol')
    train = set(range(config['seed'], config['seed'] + config['episodes']))
    validation = set(range(config['eval_seed'], config['eval_seed'] + config['eval_count']))
    if set(SEEDS) & (train | validation):
        raise ValueError('Test seed overlap')
    return config, historical


def summarize(rows, metrics):
    import numpy as np
    result = dict(num_fcs=int(rows[0]['num_fcs']), num_mcs=int(rows[0]['num_mcs']),
                  num_ev=int(rows[0]['num_ev']), checkpoint_kind='best',
                  checkpoint_episode=EPISODE, scenarios=len(rows))
    for name in metrics:
        values = np.asarray([float(row[name]) for row in rows])
        if not np.isfinite(values).all():
            raise ValueError('Non-finite metric: ' + name)
        result[name] = float(values.mean())
        result[name + '_std_across_scenarios'] = float(values.std())
    return result
