"""Isolated experiment identity; frozen physics/reward/PPO/native raw counts."""
import importlib
import torch
from . import bootstrap
from .model import Actor
from xa_model import Agent as SharedAgent

control = importlib.import_module('experiments.xor-attention.withprior_ppo_only.runtime')
HERE, ROOT = bootstrap.HERE, bootstrap.ROOT
OUTPUT = HERE / 'results/xor_attention'
MODEL = 'xor_attention_candidate_supply_demand'
VERSION = 'candidate_supply_demand_v1_withprior_ppo_only'
SCHEMA, FEATURE_MASK, FEATURE_MODE = control.SCHEMA, control.FEATURE_MASK, control.FEATURE_MODE
ObservationBuilder, SnapshotBuilder = control.ObservationBuilder, control.SnapshotBuilder
require_enabled_counts = control.require_enabled_counts


class Agent(SharedAgent):
    VERSION = VERSION

    def __init__(self, model=MODEL, device='cpu', actor_lr=3e-4, critic_lr=5e-4):
        if model != MODEL:
            raise ValueError('Wrong candidate supply-demand experiment model')
        require_enabled_counts()
        # Construct the unchanged reference first: graph and Critic initial
        # weights exactly match the existing seed42 control, before new heads.
        reference = control.Agent('xor_attention', 'cpu', actor_lr, critic_lr)
        self.model, self.device = model, torch.device(device)
        self.actor = Actor(reference.actor.graph_encoder).to(self.device)
        self.critic = reference.critic.to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
