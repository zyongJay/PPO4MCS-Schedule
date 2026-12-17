"""Resolve frozen shared physics/PPO modules without editing historical code."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ATTENTION = ROOT / 'experiments/xor-attention'
for directory in (ROOT, ATTENTION):
    sys.path.insert(0, str(directory))
import xa_bootstrap
