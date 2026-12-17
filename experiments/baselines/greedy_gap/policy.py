"""Largest observable EV.need_power within the same legal urgency TopK."""
from experiments.baselines.common import bootstrap
from observation import MCS_STAY_CANDIDATE_ID


class GreedyGapPolicy:
    name = 'greedy_gap'
    display_name = 'Greedy-gap'
    uses_randomness = False
    score_definition = 'maximum EV.need_power (kWh), the simulator trip energy deficit'

    def select(self, quasi):
        if not quasi:
            return MCS_STAY_CANDIDATE_ID
        return int(max(quasi, key=lambda ev: float(ev.need_power)).id)
