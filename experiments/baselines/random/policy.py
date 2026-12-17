"""Uniform choice among valid IDs, including Stay; no padding or input tensor."""
import math


class RandomPolicy:
    name = 'random'
    uses_randomness = True

    def select(self, candidate_ids, uniform):
        if not candidate_ids:
            raise ValueError('Empty legal action set')
        if not math.isfinite(uniform) or not 0 <= uniform < 1:
            raise ValueError('Action uniform must lie in [0, 1)')
        return int(candidate_ids[min(int(uniform * len(candidate_ids)), len(candidate_ids) - 1)])
