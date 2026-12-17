"""Unmasked XOR-Attention; all four native neighborhood counts stay enabled."""
from copy import deepcopy
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
for directory in (ROOT, BASE):
    sys.path.insert(0, str(directory))
import xa_bootstrap
import xa_model
import node_features_v15 as features

OUTPUT = BASE / 'results/withprior_ppo_only'
VERSION = 'xor_attention_withprior_ppo_only_v1'
FEATURE_MASK = 'none'
FEATURE_MODE = 'none_four_neighbor_counts_enabled_v1'
SCHEMA = deepcopy(features.OPTIMIZED_SCHEMA)
ObservationBuilder = features.OptimizedObservationBuilder
SnapshotBuilder = features.OptimizedGraphSnapshotBuilder
_NATIVE_COUNTS = SnapshotBuilder._neighborhood_counts


def require_enabled_counts():
    if (features.OPTIMIZED_SCHEMA != SCHEMA
            or features.OptimizedGraphSnapshotBuilder._neighborhood_counts is not _NATIVE_COUNTS
            or not SCHEMA['neighbor_counts'].startswith('existing_binary_edges')):
        raise RuntimeError('Require native four-count observations, without a masking context')


class Agent(xa_model.Agent):
    # Original attention architecture and initialization; unique run identity.
    VERSION = VERSION
