"""Immutable depth experiment plan and serial queue utilities."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/'plan.json').read_text())
ROOT, RESULTS, PYTHON = Path(PLAN['root']), Path(PLAN['results_root']), PLAN['python']
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
           MPLCONFIGDIR=str(HERE/'matplotlib'))


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def job_for(depth):
    return next(j for j in PLAN['jobs'] if j['num_aggre'] == depth)


def config_for(job, smoke=False, resume=False):
    cfg = dict(job['config'])
    if smoke:
        cfg.update(episodes=3 if resume else 2, max_steps=16, episodes_per_update=1, epochs=1,
                   minibatch=32, microbatch=16, eval_count=1, eval_every=1, checkpoint_every=1)
    return cfg


def arguments(cfg):
    result = []
    for key, value in cfg.items():
        if key != 'reward':
            result += ['--'+key.replace('_', '-'), str(value)]
    return result


def verify_sources():
    assert all(sha(ROOT/p) == h for p, h in PLAN['source_sha256'].items()), 'Training source changed'
    assert sha(PLAN['dataset']['path']) == PLAN['dataset']['sha256'], 'Dataset changed'
    assert all(sha(p) == h for p, h in PLAN['reference_protected_sha256'].items()), 'Baseline changed'


def command(job, device='cuda', smoke=False, resume=False):
    result = [PYTHON, '-B', '-u', str(HERE/'run_training.py'), '--num-aggre', str(job['num_aggre']), '--device', device]
    if smoke:
        result += ['--smoke']
    if resume:
        result += ['--resume']
    return result
