"""Use the established simulator, local credit ledger and pure MAPPO update."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEMO = ROOT / 'demo'
SHARED = ROOT / 'experiments/local_outcome_v1'
PPO = ROOT / 'experiments/mean_gcn_ppo_only_local_outcome_v1'
NODEONLY = HERE.parent / 'nodeonly'
METRICS = NODEONLY / 'self_feature/evaluation/metrics.py'
FORECASTER = HERE / 'results/full_training/forecaster'
OUTPUT = HERE / 'results/full_training/ppo'
for directory in (ROOT, DEMO, SHARED, PPO):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
import lo_bootstrap
