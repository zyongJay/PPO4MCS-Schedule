"""Zero-count XOR-Attention, without any auxiliary supervision."""
import importlib
from pathlib import Path

masked = importlib.import_module('experiments.xor-attention.noprior_utility.runtime')

HERE = Path(__file__).resolve().parent
BASE, ROOT = masked.BASE, masked.ROOT
OUTPUT = BASE / 'results/noprior_ppo_only'
VERSION = 'xor_attention_noprior_ppo_only_v1'
FEATURE_MASK, SCHEMA = masked.FEATURE_MASK, masked.SCHEMA
activated, mask_states = masked.activated, masked.mask_states
SnapshotBuilder, ObservationBuilder = masked.SnapshotBuilder, masked.ObservationBuilder


class Agent(masked.Agent):
    # Same initialization, encoders, task heads and optimizers; different identity.
    VERSION = VERSION
