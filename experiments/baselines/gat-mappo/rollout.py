"""Existing noprior physics/rewards with the unchanged Serve-local MAPPO GAE buffer."""
from . import bootstrap
from po_rollout import Buffer
from po_ppo import update, require_ppo_only
from experiments.baselines.gat_d3qn.environment import TrainingEngine
from experiments.baselines.gat_d3qn.rollout import collect as collect_shared


def collect(agent,cfg,episode,buffer=None,*,greedy=False,seed=None):
    require_ppo_only(cfg)
    storage=Buffer() if buffer is None else buffer
    return collect_shared(agent,cfg,episode,storage,greedy=greedy,seed=seed)
