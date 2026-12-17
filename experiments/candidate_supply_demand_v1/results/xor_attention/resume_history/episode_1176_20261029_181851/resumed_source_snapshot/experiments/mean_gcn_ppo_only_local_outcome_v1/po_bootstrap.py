"""Resolve unchanged Mean-GCN/local-outcome dependencies without editing them."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MEAN = ROOT / 'experiments/mean_gcn_local_outcome_v1'
SHARED = ROOT / 'experiments/local_outcome_v1'
DEMO = ROOT / 'demo'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True,garbage_collection_threshold:0.8')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mean-gcn-ppo-only-matplotlib')
sys.path.insert(0, str(MEAN))
import mg_bootstrap

for directory in (ROOT, DEMO, SHARED, MEAN, HERE):
    value = str(directory)
    if value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)
