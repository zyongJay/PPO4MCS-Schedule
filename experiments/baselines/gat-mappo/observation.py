"""Identical noprior observations and physical candidates to GAT-D3QN."""
from copy import deepcopy
from . import bootstrap
from experiments.baselines.gat_d3qn.observation import ObservationBuilder, SnapshotBuilder, SCHEMA as GAT_SCHEMA
SCHEMA = deepcopy(GAT_SCHEMA)
SCHEMA.update(experiment='gat_mappo_noprior_local_outcome_v1',
    controller='parameter-shared MAPPO actors; centralized per-MCS value critic',
    task_head='unchanged XOR distance actor and centralized critic; independent GAT encoders',
    loss='PPO clip + entropy, separate value MSE; no auxiliary loss')
