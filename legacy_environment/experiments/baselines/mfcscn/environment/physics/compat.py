"""No-learning compatibility for the frozen physical World lifecycle.

These hooks supply zero metadata only. LPPO's sole reward is computed from
observed station pressure in environment/engine.py, outside World.
"""
from .config import POWER_UNIT
from .core import euclidean_distance

FAILURE_RESPONSIBILITY_DECAY = .92
FAILURE_RESPONSIBILITY_MAX_AGE_STEPS = 12
MCS_SUCCESS_BASE_CREDIT = .2
MCS_SUCCESS_RESCUE_CREDIT = .8
RESCUE_SUCCESS_THRESHOLD = .5


class ObservationBuilder:
    @staticmethod
    def get_physically_reachable_fcss(mcs, fcss):
        result = []
        for f in fcss:
            km = euclidean_distance(*mcs.pos, *f.pos) / 1000.
            if float(mcs.remain) > km * POWER_UNIT:
                result.append((f, km, km * POWER_UNIT))
        return sorted(result, key=lambda item: item[1])


class RewardBuilder:
    @staticmethod
    def compute_mcs_spatial_features(*args):
        return dict(attraction=0., immediate_iev_demand=0., mcs_competition=0.,
                    fcs_competition=0., competition=0., potential=0.)

    @staticmethod
    def compute_low_spatial_features(*args):
        return dict(attraction=0., immediate_iev_attraction=0., mcs_competition=0.,
                    fcs_competition=0., desirability=0.)

    @staticmethod
    def compute_best_available_serve_potential(*args):
        return 0.

    @staticmethod
    def compute_failure_responsibility_weights(*args):
        return {}

    @staticmethod
    def compute_success_credit(*args):
        return 0.
