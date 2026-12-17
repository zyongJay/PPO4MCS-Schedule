"""Overlay the four entropy experiments using the existing LR/depth plot style."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl-xorsgat-training-comparison')
import hashlib
import importlib.util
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
STYLE_PATH = HERE/'plot_style.py'
spec = importlib.util.spec_from_file_location('existing_curve_style', STYLE_PATH)
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
COEFFICIENTS = (.1, .05, .005, .001)
GROUP = dict(key='entropy_coef', runs=[f'entropy_coef_{v:g}' for v in COEFFICIENTS],
             labels=[f'entropy_coef = {v:g}' for v in COEFFICIENTS])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plt.rcdefaults()
    plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    reference = json.loads((HERE/'baseline_reference.json').read_text())
    baseline = json.loads(Path(reference['config']).read_text())
    data = {}; inputs = {}; exports = []
    for value, key in zip(COEFFICIENTS, GROUP['runs']):
        run = HERE/key
        cfg = json.loads((run/'config.json').read_text())
        completed = json.loads((run/'completed.json').read_text())
        training = pd.read_csv(run/'training_log.csv')
        updates = pd.read_csv(run/'updates.csv')
        assert cfg['entropy_coef'] == value and cfg['aggregation']['layers'] == 2
        for field in ('model', 'episodes', 'seed', 'max_steps', 'episodes_per_update', 'epochs',
                      'minibatch', 'microbatch', 'actor_lr', 'critic_lr', 'gamma', 'gae_lambda',
                      'clip', 'reward', 'eval_seed', 'eval_count', 'readout_version'):
            assert cfg[field] == baseline[field], (key, field)
        assert training.episode.tolist() == list(range(1, 1501)), key
        assert updates.update_index.tolist() == list(range(1, 189)), key
        assert completed['episode'] == 1500 and completed['updates'] == 188
        frames = dict(training=training, training_unique_updates=training.drop_duplicates('update_index'))
        curves = {}
        for metric, title, ylabel, source, window, scale in style.METRICS:
            frame = frames[source]
            x = frame.episode.to_numpy(dtype=int)
            raw = frame[metric].to_numpy(dtype=float)*scale
            assert np.isfinite(raw).all(), (key, metric)
            minimum = 40 if source == 'training' else 1
            smooth = pd.Series(raw).rolling(window, min_periods=minimum).mean().to_numpy()
            if source == 'training':
                assert np.isnan(smooth[:39]).all() and np.isfinite(smooth[39:]).all()
                assert x[39] == 40 and x[-1] == 1500
            else:
                assert len(x) == 188 and np.isfinite(smooth).all()
            curves[metric] = (x, raw, smooth)
            exports.extend(dict(run=key, entropy_coef=value, metric=metric, source=source,
                                episode=int(e), raw_value=float(a), smoothed_value=float(b),
                                window=window, min_periods=minimum) for e, a, b in zip(x, raw, smooth))
        data[key] = curves
        inputs[key] = dict(path=str(run), entropy_coef=value, actor_lr=cfg['actor_lr'],
                           critic_lr=cfg['critic_lr'], layers=2, episodes=1500, updates=188,
                           source_sha256={name:sha(run/name) for name in
                               ('config.json', 'training_log.csv', 'updates.csv', 'completed.json')})
    csv_path = HERE/'entropy_coef_training_curves_data.csv'
    pd.DataFrame(exports).to_csv(csv_path, index=False)
    figure = plt.figure(figsize=(18, 9), constrained_layout=True)
    axes = style.draw_group(figure, GROUP, data)
    assert len(axes.flat) == 6
    for ax in axes.flat:
        assert len(ax.lines) == 4
        assert [item.get_text() for item in ax.get_legend().get_texts()] == GROUP['labels']
    outputs = []
    for extension in ('png', 'pdf'):
        path = HERE/f'entropy_coef_training_curves.{extension}'
        figure.savefig(path, dpi=130)
        outputs.append(str(path))
    plt.close(figure)
    for run in inputs.values():
        assert all(sha(Path(run['path'])/name) == digest for name, digest in run['source_sha256'].items())
    manifest = dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                    group=GROUP, curves_per_subplot=4, baseline_included=False, input_runs=inputs,
                    metrics=[dict(field=m[0], title=m[1], source=m[3], window=m[4],
                                  min_periods=40 if m[3] == 'training' else 1) for m in style.METRICS],
                    style=dict(figsize=[18, 9], dpi=130, layout='2x3_constrained', raw_curves_visible=False,
                               smoothed_linewidth=1.5, grid_alpha=.2, success_unit='fraction',
                               legend='four_entropy_coefficients_in_every_subplot'),
                    source_data_unchanged=True, plotting_script_sha256=sha(Path(__file__)),
                    shared_style_path=str(STYLE_PATH), shared_style_sha256=sha(STYLE_PATH),
                    plotted_data=str(csv_path), plotted_data_sha256=sha(csv_path), outputs=outputs)
    (HERE/'entropy_coef_training_curves_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(outputs=outputs, runs=GROUP['runs'], curves_per_subplot=4), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
