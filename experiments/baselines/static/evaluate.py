"""Evaluate Static with the current shared physics and recharge controller."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.baselines.common.evaluation import main
from experiments.baselines.static.policy import StaticPolicy

if __name__ == '__main__':
    main(StaticPolicy)
