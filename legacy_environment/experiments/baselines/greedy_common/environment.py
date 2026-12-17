"""Greedy selectors on the frozen, observation-free physical rule engine."""
from experiments.baselines.common.environment import RuleEngine
from observation import MCS_STAY_CANDIDATE_ID


class CandidateIDAdapter:
    """Use the existing ID-callback branch without changing the frozen engine.

    Its historical ``uses_randomness`` flag chooses the callback signature
    (candidate IDs, uniform). Greedy selection ignores that stateless uniform
    completely; it is deterministic and does not sample an action. This
    preserves the complete original High/recharge/action construction path.
    """
    uses_randomness = True

    def __init__(self, policy, evs):
        self.policy = policy
        self.evs = {int(ev.id): ev for ev in evs}

    def select(self, candidate_ids, unused_uniform):
        quasi = [self.evs[int(cid)] for cid in candidate_ids if cid != MCS_STAY_CANDIDATE_ID]
        chosen = self.policy.select(quasi)
        if chosen not in candidate_ids:
            raise RuntimeError('Greedy selected outside the legal TopK')
        return chosen


class GreedyEngine(RuleEngine):
    def prepare(self, policy):
        return super().prepare(CandidateIDAdapter(policy, self.world.EVs))
