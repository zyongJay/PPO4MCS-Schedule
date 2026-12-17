"""Reproducible four-run num_aggre training comparison from original CSVs."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl-xorsgat-training-comparison')
import hashlib
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'experiments/candidate_cross_channel_v1/results/xor_attention/env_fixed_retrain_20261105_150431'
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
METRICS = [
    ('actor_total_loss', 'Actor loss', '', 'training_unique_updates', 5, 1.),
    ('critic_loss', 'Local Critic loss (half MSE)', '', 'training_unique_updates', 5, 1.),
    ('local_return_per_mcs', 'Local Outcome return / MCS', '', 'training', 40, 1.),
    ('charge_success_rate', 'EV success / resolved', '', 'training', 40, 1.),
    ('avg_ev_charging_delay_min', 'EV wait delay (min)', '', 'training', 40, 1.),
    ('total_ev_charging_net_profit', 'MCS + FCS operating net profit', '', 'training', 40, 1.),
]
RUNS = {
    'baseline': BASE,
    'num_aggre_1': HERE / 'num_aggre_1',
    'num_aggre_3': HERE / 'num_aggre_3',
    'num_aggre_4': HERE / 'num_aggre_4',
}
GROUPS = [{'key': 'num_aggre', 'title': '聚合层数对比｜XORSGAT · lr=0.0005', 'runs': ['num_aggre_1', 'baseline', 'num_aggre_3', 'num_aggre_4'], 'labels': ['K = 1', 'K = 2 (baseline)', 'K = 3', 'K = 4']}]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_runs():
    data = {}; manifest = {}; exports = []
    reference_config = json.loads((BASE/'config.json').read_text())
    for key, run in RUNS.items():
        cfg = json.loads((run/'config.json').read_text())
        done = json.loads((run/'completed.json').read_text())
        training = pd.read_csv(run/'training_log.csv')
        updates = pd.read_csv(run/'updates.csv')
        assert training.episode.tolist() == list(range(1, 1501)), key
        assert len(updates) == 188 and updates.update_index.tolist() == list(range(1, 189)), key
        assert updates.episode.is_unique and updates.episode.iloc[-1] == 1500, key
        assert done['episode'] == 1500 and done['updates'] == 188, key
        for field in ('model', 'episodes', 'seed', 'max_steps', 'episodes_per_update', 'epochs', 'minibatch',
                      'microbatch', 'gamma', 'gae_lambda', 'entropy_coef', 'clip', 'reward', 'eval_seed', 'eval_count'):
            assert cfg[field] == reference_config[field], (key, field)
        if key.startswith('lr_'):
            expected = float(key[3:])
            assert cfg['actor_lr'] == cfg['critic_lr'] == expected
            assert cfg['aggregation']['layers'] == 2
        else:
            assert cfg['actor_lr'] == .0003 and cfg['critic_lr'] == .0005
            expected = int(key[-1]) if key.startswith('num_aggre_') else 2
            assert cfg['aggregation']['layers'] == expected
        # Match the native single-model plot: each loss update is anchored
        # at the first episode carrying that update's metrics (1,9,...1497).
        frames = dict(training=training, training_unique_updates=training.drop_duplicates('update_index'))
        curves = {}
        for metric, title, ylabel, source, window, scale in METRICS:
            frame = frames[source]
            raw = frame[metric].to_numpy(dtype=float)*scale
            assert np.isfinite(raw).all(), (key, metric)
            min_periods = 40 if source == 'training' else 1
            smooth = pd.Series(raw).rolling(window, min_periods=min_periods).mean().to_numpy()
            if source == 'training':
                assert np.isnan(smooth[:39]).all() and np.isfinite(smooth[39:]).all()
            else:
                assert np.isfinite(smooth).all()
            x = frame.episode.to_numpy(dtype=int)
            curves[metric] = (x, raw, smooth)
            exports.extend(dict(run=key, metric=metric, source=source, episode=int(episode),
                                raw_value=float(a), smoothed_value=float(b), window=window, min_periods=min_periods)
                           for episode, a, b in zip(x, raw, smooth))
        data[key] = curves
        manifest[key] = dict(path=str(run), actor_lr=cfg['actor_lr'], critic_lr=cfg['critic_lr'],
                             layers=cfg['aggregation']['layers'], episodes=1500, updates=188,
                             source_sha256={name:sha(run/name) for name in
                                 ('config.json', 'training_log.csv', 'updates.csv', 'completed.json')})
    pd.DataFrame(exports).to_csv(HERE/'plotted_data.csv', index=False)
    return data, manifest


def draw_group(container, group, data):
    axes = container.subplots(2, 3, squeeze=False)
    for i, (run, label) in enumerate(zip(group['runs'], group['labels'])):
        color = COLORS[i]
        for ax, (metric, title, ylabel, source, window, scale) in zip(axes.flat, METRICS):
            x, raw, smooth = data[run][metric]
            ax.plot(x, smooth, color=color, lw=1.5, label=label, zorder=3)
    for ax, (metric, title, ylabel, source, window, scale) in zip(axes.flat, METRICS):
        ax.set(title=title, xlabel='Episode')
        ax.grid(alpha=.2)
        legend = ax.legend(loc='best', fontsize=9, framealpha=.9)
        assert [item.get_text() for item in legend.get_texts()] == group['labels']
    return axes


def main():
    plt.rcdefaults()
    plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    data, sources = load_runs()
    outputs = []
    for group in GROUPS:
        figure = plt.figure(figsize=(18, 9), constrained_layout=True)
        draw_group(figure, group, data)
        output_dir = ROOT/'extended_results'/f"{group['key']}_comp"
        for ext in ('png', 'pdf'):
            path = output_dir/f"{group['key']}_training_curves.{ext}"
            figure.savefig(path, dpi=130)
            outputs.append(str(path))
        plt.close(figure)
    # Guard source data against accidental mutation while plotting.
    for run in sources.values():
        for name, digest in run['source_sha256'].items():
            assert sha(Path(run['path'])/name) == digest
    manifest = dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    groups=GROUPS, metrics=[dict(field=m[0], title=m[1], source=m[3], window=m[4], scale=m[5],
                                               min_periods=40 if m[3] == 'training' else 1) for m in METRICS],
                    same_metric_axis_limits_across_experiments=False, smoothing='trailing_mean_business_min40_loss_min1',
                    style_reference='experiments/local_outcome_v1/train.py:plot',
                    style=dict(figsize=[18, 9], dpi=130, layout='2x3_constrained', raw_curves_visible=False,
                               smoothed_linewidth=1.5, grid_alpha=.2,
                               success_unit='fraction', legend='four_experiment_labels_in_every_subplot'),
                    baseline_display_lr=.0005, baseline_actual_actor_lr=.0003, baseline_actual_critic_lr=.0005,
                    input_runs=sources, source_data_unchanged=True, plotted_data_sha256=sha(HERE/'plotted_data.csv'),
                    plotting_script_sha256=sha(Path(__file__)), outputs=outputs,
                    advisory_resume_runs=['num_aggre_4'])
    (HERE/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(outputs=outputs, unique_runs=len(data), curves_per_group=4), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
