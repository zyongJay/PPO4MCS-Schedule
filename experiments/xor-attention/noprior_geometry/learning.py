"""Reuse geometry sampling, loss, PPO and GAE without changing shared files."""
from dataclasses import replace
from . import runtime
from eg_auxiliary import OBJECTIVE, CONTRACT, validate as shared_validate
from eg_rollout import Buffer, collect as shared_collect
from eg_ppo import update as shared_update


def geometry_config(cfg):
    """The shared validator names XORSGCN; only adapt its model-name guard."""
    return replace(cfg, model='xorsgcn')


def validate(cfg):
    if cfg.model != 'xor_attention':
        raise ValueError('Require XOR-Attention')
    shared_validate(geometry_config(cfg))


def collect(agent, cfg, episode, buffer=None, *, greedy=False, seed=None):
    validate(cfg)
    return shared_collect(agent, geometry_config(cfg), episode, buffer, greedy=greedy, seed=seed)


def update(agent, buffer, cfg, update_index):
    validate(cfg)
    return shared_update(agent, buffer, geometry_config(cfg), update_index)
