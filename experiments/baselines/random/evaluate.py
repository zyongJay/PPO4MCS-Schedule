"""Evaluate uniform legal-action Random, including Stay."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.baselines.common.evaluation import main
from experiments.baselines.random.policy import RandomPolicy

if __name__ == '__main__':
    main(RandomPolicy)
