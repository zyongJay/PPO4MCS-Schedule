"""Identical Mean-GCN networks; only checkpoint experiment identity changes."""
import po_bootstrap
from mg_model import Agent as MeanAgent


class Agent(MeanAgent):
    VERSION = 'mean_gcn_ppo_only_local_outcome_v1'
