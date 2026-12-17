"""Resolve the existing simulator without changing its source or checkpoints."""
from pathlib import Path
import sys

BASELINES = Path(__file__).resolve().parents[1]
ROOT = BASELINES.parents[1]
SHARED = ROOT / 'experiments/local_outcome_v1'
for directory in (ROOT, ROOT / 'demo', SHARED):
    value = str(directory)
    if value not in sys.path:
        sys.path.insert(0, value)

import lo_bootstrap  # noqa: E402
