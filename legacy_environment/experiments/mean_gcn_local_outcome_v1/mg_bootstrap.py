"""Locate unchanged local-outcome training components without editing them."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = ROOT / 'experiments' / 'local_outcome_v1'
DEMO = ROOT / 'demo'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True,garbage_collection_threshold:0.8')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mean-gcn-local-outcome-v1-matplotlib')
sys.path.insert(0, str(SHARED))
import lo_bootstrap  # Initializes the shared simulator imports/environment.

# Our train/audit/model modules must win over identically named shared files.
for directory in (DEMO, SHARED, HERE):
    value = str(directory)
    if value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)
