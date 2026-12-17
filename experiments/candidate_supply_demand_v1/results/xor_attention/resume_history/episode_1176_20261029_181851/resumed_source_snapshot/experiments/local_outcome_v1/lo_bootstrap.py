"""Resolve shared physics/graph primitives; never import another experiment."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEMO = ROOT / 'demo'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True,garbage_collection_threshold:0.8')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/local-outcome-v1-matplotlib')
# Local entry/modules must win over demo/train.py and other historical names.
for directory in (DEMO, HERE):
    value = str(directory)
    if value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)


def simulator_cwd():
    os.chdir(DEMO)
