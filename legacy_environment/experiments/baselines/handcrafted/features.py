"""Five MCS features and six v10 candidate features; no candidate-count input."""
from . import bootstrap
import numpy as np
from config import (MCS_BATTERY_CAPACITY, MAX_SERVE_OPTION_STEPS,
                    MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS)
from low_spatial import (compute_low_candidate_metrics, compute_low_stay_metrics,
                         ev_service_opportunity)

SELF_FIELDS = ('remain_ratio', 'local_unserved_opportunity_ratio',
               'voluntary_wait_progress', 'serve_elapsed_progress',
               'no_candidate_replan_progress')
CANDIDATE_FIELDS = ('urgency_demand', 'distance_ratio', 'attraction',
                    'immediate_iev_attraction', 'mcs_competition', 'fcs_competition')
RELATION_FIELDS = ('is_stay', 'distance_map_diagonal_ratio', 'energy_safety_margin_ratio')
SELF_DIM = len(SELF_FIELDS)
CANDIDATE_DIM = len(CANDIDATE_FIELDS) + len(RELATION_FIELDS)
SCHEMA = dict(version='handcrafted_v10_self5_candidate6_relation3_v1',
    mcs=list(SELF_FIELDS), candidate=list(CANDIDATE_FIELDS), relation=list(RELATION_FIELDS),
    candidate_count_feature=False, node_embedding_dim=32, graph_construction=False,
    learned_message_passing=False, handcrafted_neighborhood_aggregation=True,
    actor_context='remaining_time_only_after_encoding',
    stay_actor='current independent stay_cost; candidate features used by Critic',
    feature_source='demo/low_spatial.py; v10 formulas and constants unchanged',
    mcs_progress='wait/10; Serve elapsed/MAX_SERVE_OPTION_STEPS; no-candidate/MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS',
    candidate_storage='six handcrafted columns followed by three shared relation columns')


def mcs_features(mcs, phase=(0, 0)):
    opportunity = sum(ev_service_opportunity(e) for e in mcs.near_quasi if e.is_quasi)
    alternatives = (sum(not other.is_broken and not other.is_energy_stranded
                        for other in mcs.near_idle_mcs)
                    + sum(f.available_slots for f in mcs.near_available_fcs))
    elapsed, no_candidate = phase
    values = np.asarray([
        np.clip(mcs.remain / MCS_BATTERY_CAPACITY, 0., 1.),
        opportunity / (opportunity + alternatives + 1e-8),
        max(float(getattr(mcs, 'consecutive_voluntary_wait_steps', 0)), 0.) / 10.,
        elapsed / MAX_SERVE_OPTION_STEPS,
        no_candidate / MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS,
    ], np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite MCS handcrafted features')
    return values


def candidate_features(mcs, quasi=None):
    metrics = (compute_low_stay_metrics(mcs) if quasi is None
               else compute_low_candidate_metrics(mcs, quasi))
    values = np.asarray([metrics[name] for name in CANDIDATE_FIELDS], np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite candidate handcrafted features')
    return values
