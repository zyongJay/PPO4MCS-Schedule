"""XORSGCN-only six-panel curves and a strict Low-update logging contract.

No historical High Actor/Critic, combined loss, spatial diagnostics, or
disabled ranking metrics are selected from the shared PPO return dictionary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


TRAINING_LOG_SCHEMA_VERSION = 'xorsgcn_low_only_six_panel_v4_operating_net_profit'
CURVE_PANELS = (
    ('low_actor_total_loss', 'Actor Loss', 'PPO - entropy bonus + auxiliary', True),
    ('low_critic_loss', 'Critic Loss', '0.5 * MSE(V, return target)', True),
    ('low_episode_return_per_mcs', 'Reward', 'Episode Low return / MCS', False),
    ('charge_success_rate', 'EV Charging Success Rate', 'Success / (success + failure)', False),
    ('avg_ev_charging_delay_min', 'EV Charging Delay', 'IEV waiting minutes / resolved EV', False),
    ('total_ev_charging_net_profit', 'MCS + FCS EV Net Profit', 'After MCS reposition/recharge travel costs (currency)', False),
)
UPDATE_METRIC_FIELDS = (
    'low_actor_loss', 'low_actor_total_loss', 'low_critic_loss', 'low_entropy',
    'low_success_loss', 'low_auxiliary_loss', 'low_actor_grad_norm', 'low_critic_grad_norm',
    'low_approx_kl', 'low_clip_fraction', 'timing_ppo_optimization_seconds',
    'cuda_peak_after_ppo_mb', 'cuda_reserved_peak_after_ppo_mb',
    'cuda_cache_release_triggered', 'cuda_cache_released_mb',
)
OPTIONAL_DIAGNOSTIC_FIELDS = (
    'timing_full_diagnostic_seconds', 'low_preupdate_logprob_max_abs_error',
    'low_preupdate_ratio_mean', 'low_explained_variance',
)


def training_update_metrics(metrics, *, preupdate_diagnostics=False, low_sample_count):
    """Whitelist measured Low metrics; never log untrained High's zero losses."""
    fields = UPDATE_METRIC_FIELDS + (OPTIONAL_DIAGNOSTIC_FIELDS if preupdate_diagnostics else ())
    selected = {name: metrics.get(name, float('nan')) for name in fields}
    if not low_sample_count:
        # No optimizer step is not evidence for zero loss/convergence.
        for name in fields:
            if name.startswith('low_'):
                selected[name] = float('nan')
    return selected


def episode_window_mean(episodes, values, window):
    """Smooth over episode spans, not duplicated PPO updates or missing values."""
    episodes, values = np.asarray(episodes), np.asarray(values, dtype=float)
    left = np.searchsorted(episodes, episodes - window + 1)
    valid = np.isfinite(values)
    sums = np.r_[0., np.cumsum(np.where(valid, values, 0.))]
    counts = np.r_[0, np.cumsum(valid)]
    sums, counts = sums[1:] - sums[left], counts[1:] - counts[left]
    return np.divide(sums, counts, out=np.full(len(values), np.nan), where=counts > 0)


def plot_curves(rows, path, window):
    """Only the six specified panels, with one loss point per PPO update."""
    import matplotlib.pyplot as plt
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    try:
        for axis, (key, title, unit, is_update) in zip(axes.flat, CURVE_PANELS):
            data = frame.drop_duplicates('update_index', keep='last') if is_update else frame
            episodes, values = data['episode'].to_numpy(), data[key].to_numpy(dtype=float)
            axis.plot(episodes, values, alpha=.25, linewidth=.8,
                      marker='.' if len(data) == 1 else None,
                      label='Raw update' if is_update else 'Raw episode')
            axis.plot(episodes, episode_window_mean(episodes, values, window), linewidth=1.7,
                      marker='.' if len(data) == 1 else None, label=f'{window}-episode mean')
            axis.set_title(title)
            axis.set_xlabel('Episode')
            axis.set_ylabel(unit)
            axis.grid(alpha=.25)
            axis.legend(fontsize=8)
            if key == 'charge_success_rate':
                axis.set_ylim(0.6, 1.0)
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)
