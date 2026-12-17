"""Training helpers shared by the v15 unsigned ablations."""
from __future__ import annotations

import train_v15 as v15_train

def ppo_update_with_cache_release(*args, **kwargs):
    """Use the same throttled cache policy as signed v15."""
    return v15_train.ppo_update_with_v15_metrics(*args, **kwargs)


__all__ = ['ppo_update_with_cache_release']
