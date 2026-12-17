"""Stay during Serve; no observation or candidate tensor is needed."""
from experiments.baselines.common.environment import MCS_STAY_CANDIDATE_ID


class StaticPolicy:
    name = 'static'
    uses_randomness = False

    def select(self):
        return MCS_STAY_CANDIDATE_ID
