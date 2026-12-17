"""Independent original-inspired observation and reward; frozen physical simulator."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEMO = ROOT / 'demo'
SHARED = ROOT / 'experiments/local_outcome_v1'
for directory in (ROOT, DEMO, SHARED):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
import lo_bootstrap
