"""Isolated zero-count variant; frozen NodeOnly implementation stays intact."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import numpy as np
from experiments.baselines.nodeonly import bootstrap, model, observation, inference
from experiments.baselines.nodeonly import train as training, evaluate as evaluation
from config import NUM_MCS, NUM_EV

HERE = Path(__file__).resolve().parent
OUTPUT = bootstrap.HERE / 'results/self-feature'
VERSION = 'baseline_nodeonly_self_feature_ppo_local_outcome_v1'
SCHEMA = deepcopy(observation.SCHEMA)
SCHEMA.update(version='nodeonly_optimized_self_feature_zero_counts_v1',
              neighbor_counts='disabled: all four slots fixed to zero for MCS and EV',
              masked_fields=list(SCHEMA['mcs'][-4:]),
              mask_application='observation snapshot, before both Actor and Critic',
              input_width_unchanged=True)
_base_hashes = training.source_hashes


def zero_counts(self):
    """Do not compute neighborhood statistics; retain their four zero slots."""
    return np.zeros((NUM_MCS, 4), np.float32), np.zeros((NUM_EV, 4), np.float32)


def source_hashes():
    hashes = _base_hashes()
    hashes.update({str(p.relative_to(bootstrap.ROOT)): training.sha256(p)
                   for p in sorted(HERE.glob('*.py'))})
    return hashes


@contextmanager
def activated():
    """Apply variant bindings only in this process, restoring them on exit.

    Observations, checkpoint identities, source snapshots, training and
    Actor-only evaluation all use the same mask. No trainer/model formulas
    or frozen files are edited, and the paused experiment is unaffected.
    """
    with ExitStack() as stack:
        for obj, name, value in (
            (observation.NodeSnapshotBuilder, 'counts', zero_counts),
            (observation, 'SCHEMA', SCHEMA),
            (model, 'SCHEMA', SCHEMA),
            (model.Agent, 'VERSION', VERSION),
            (inference, 'SCHEMA', SCHEMA),
            (training, 'SCHEMA', SCHEMA),
            (training, 'source_hashes', source_hashes),
            (evaluation, 'source_hashes', source_hashes),
        ):
            stack.enter_context(patch.object(obj, name, value))
        yield


def with_default(arguments, option, value):
    if not any(arg.split('=', 1)[0] == option for arg in arguments):
        return [*arguments, option, str(value)]
    return list(arguments)
