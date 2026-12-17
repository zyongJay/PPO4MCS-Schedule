"""Fixed100 evaluation of Greedy-gap; no training or reward."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.baselines.greedy_gap.policy import GreedyGapPolicy
from experiments.baselines.greedy_common.evaluation import main

if __name__=='__main__':main(GreedyGapPolicy)
