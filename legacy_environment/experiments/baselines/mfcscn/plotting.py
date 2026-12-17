"""Actual MAPPO curves plus online frozen-predictor errors."""
import numpy as np
from . import bootstrap
from experiments.local_outcome_v1.train import plot as local_plot


def plot(history, path):
    local_plot(history, path)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    if not history:
        return
    d = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ('mae', 'rmse')):
        for prefix, label in (('forecast', 'Frozen LightGBM'), ('persistence', 'Current workload')):
            y = d[prefix + '_' + metric]
            ax.plot(d.episode, y, alpha=.12)
            ax.plot(d.episode, y.rolling(20, min_periods=1).mean(), label=label)
        ax.set(xlabel='Episode', ylabel=metric.upper(), title='Online prediction '+metric.upper())
        ax.grid(alpha=.2); ax.legend()
    fig.tight_layout()
    temporary = path.parent / 'forecast_online_curves.tmp.png'
    fig.savefig(temporary, dpi=130); plt.close(fig)
    temporary.replace(path.parent / 'forecast_online_curves.png')
