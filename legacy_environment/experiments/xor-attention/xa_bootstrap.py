"""Resolve shared PPO/physics without modifying historical experiment sources."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PPO = ROOT / 'experiments/mean_gcn_ppo_only_local_outcome_v1'
sys.path.insert(0, str(PPO))
import po_bootstrap

MEAN, SHARED, DEMO = po_bootstrap.MEAN, po_bootstrap.SHARED, po_bootstrap.DEMO
for directory in (ROOT, DEMO, SHARED, MEAN, PPO, HERE):
    value = str(directory)
    if value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)
