"""Isolated zero-count XOR-Attention variant with the existing Utility loss."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
for directory in (ROOT, BASE):
    sys.path.insert(0, str(directory))
import xa_bootstrap
import xa_model
import lo_model
import node_features_v15 as features
from observation_v15 import MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT

OUTPUT = BASE / 'results/noprior_utility'
VERSION = 'xor_attention_noprior_action_utility_v1'
FEATURE_MASK = 'MCS[14:18],FCS[6:10],EV[9:13] fixed to zero'
SCHEMA = deepcopy(features.OPTIMIZED_SCHEMA)
SCHEMA.update(
    feature_mask_version='zero_four_neighbor_counts_all_types_v1',
    neighbor_counts='disabled: four zero slots on MCS, FCS and EV',
    masked_fields=list(features.COUNT_FIELDS),
    masked_node_types=['mcs', 'fcs', 'ev'],
    graph_edges_unchanged=True, input_width_unchanged=True)


def zero_counts(self, relations):
    """Keep widths and actual edges; do not compute neighborhood counts."""
    return tuple(np.zeros((count, 4), np.float32)
                 for count in (MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT))


def mask_states(states):
    """Reference transform for diagnostics, including the current-MCS index."""
    result = np.array(states, copy=True)
    cursor = 1
    for count, width in ((MCS_NODE_COUNT, 18), (FCS_NODE_COUNT, 10), (EV_NODE_COUNT, 13)):
        end = cursor + count * width
        result[..., cursor:end].reshape(-1, count, width)[..., -4:] = 0
        cursor = end
    return result


class SnapshotBuilder(features.OptimizedGraphSnapshotBuilder):
    _neighborhood_counts = zero_counts


class ObservationBuilder(features.OptimizedObservationBuilder):
    def __init__(self, world):
        super().__init__(world)
        self.graph_builder = SnapshotBuilder(world)


@contextmanager
def activated():
    """Mask training/validation observations and checkpoint schema in-process."""
    with ExitStack() as stack:
        for obj, name, value in (
            (features.OptimizedGraphSnapshotBuilder, '_neighborhood_counts', zero_counts),
            (features, 'OPTIMIZED_SCHEMA', SCHEMA),
            (lo_model, 'OPTIMIZED_SCHEMA', SCHEMA),
        ):
            stack.enter_context(patch.object(obj, name, value))
        yield


class Agent(xa_model.Agent):
    """Exactly the existing Actor/Critic and optimizers; distinct checkpoints."""
    VERSION = VERSION

    def save(self, path, metadata):
        with activated():
            super().save(path, metadata)

    @classmethod
    def load(cls, path, device='cpu', *, optimizers=False):
        with activated():
            return super().load(path, device, optimizers=optimizers)
