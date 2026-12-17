"""Isolated Best880 EV-energy grid; do not edit the running size suite."""
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parent
BUNDLE = CODE.parent
sys.path.insert(0, str(BUNDLE))
from protocol import (ROOT, MODEL, EPISODE, CHECKPOINT, CHECKPOINT_SHA256, REFERENCE,
                      SEEDS, HORIZON, now, sha, verify_sources, read_csv,
                      write_csv, write_json)

MEANS = (30, 35, 40, 45, 50)
DEVIATIONS = (8, 10, 12, 14, 16)
COUNTS = dict(ev=300, mcs=10, fcs=5)
X_LABEL = 'Average residual electricity of EVs(kwh)'
HATCHES = {8: '////', 10: '\\\\', 12: 'xxxx', 14: '----', 16: '||||'}


def directory(mean, deviation):
    return CODE / f'result_mean_{mean}_std_{deviation}'


def source_paths():
    return sorted([*CODE.glob('*.py'), BUNDLE / 'protocol.py',
                   BUNDLE / 'mcs_extension/evaluate_scale.py',
                   BUNDLE / 'mcs_extension/paired_world.py'])


def load_policy():
    sys.path.insert(0, str(BUNDLE / 'mcs_extension'))
    import evaluate_scale
    return evaluate_scale, evaluate_scale.load_policy(COUNTS['mcs'], COUNTS['ev'])
