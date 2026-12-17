"""Isolated NodeOnly modules; preserve all frozen reference sources."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHARED = ROOT / 'experiments/local_outcome_v1'
PPO = ROOT / 'experiments/mean_gcn_ppo_only_local_outcome_v1'
DEMO = ROOT / 'demo'
for directory in (ROOT, DEMO, SHARED, PPO):
    value = str(directory)
    if value not in sys.path:
        sys.path.insert(0, value)
import lo_bootstrap
