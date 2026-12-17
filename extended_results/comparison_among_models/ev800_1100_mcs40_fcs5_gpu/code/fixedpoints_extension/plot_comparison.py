"""Combine read-only old EV300–700 and new EV800–1100 results."""
import json
import math
import os
from pathlib import Path
import statistics
import sys
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment import (HERE, PROJECT, RUN, MODELS as ORIGINAL_MODELS, EVS, RULES,
                        output, previous_output as original_previous_output,
                        completed as original_completed)
from protocol import case, SEEDS, read_csv, write_csv, write_json, sha, now


MODEL = 'sa-madrl-m-original-fixedpoints'
MODELS = (*ORIGINAL_MODELS, MODEL)
MODEL_DIR = HERE / 'models' / MODEL


def previous_output(model, ev):
    if model == MODEL:
        return MODEL_DIR / ('ev' + str(ev))
    return original_previous_output(model, ev)


def completed(c):
    if c['model'] != MODEL:
        return original_completed(c)
    d = output(c)
    if not (d / 'completed.json').exists():
        return False
    marker = json.loads((d / 'completed.json').read_text())
    entry = json.loads((MODEL_DIR / 'checkpoint_manifest.json').read_text())
    return marker['scenarios'] == 100 and marker['case'] == c and marker['checkpoint_sha256'] == entry['checkpoint_sha256']


def backup_previous_plots():
    archive = HERE / 'archive/before_fixedpoints_20261109'
    if archive.exists():
        return archive
    archive.mkdir(parents=True)
    hashes = {}
    for parent in ('figures', 'tables'):
        (archive / parent).mkdir()
        for path in sorted((HERE / parent).iterdir()):
            if path.is_file():
                shutil.copyfile(path, archive / parent / path.name)
                hashes[str(path.relative_to(HERE))] = sha(path)
    manifest = HERE / 'results_manifest.json'
    shutil.copyfile(manifest, archive / manifest.name)
    hashes[manifest.name] = sha(manifest)
    write_json(archive / 'backup_manifest.json', dict(created_at=now(), original_files_sha256=hashes,
        reason='add independently evaluated fixed-point latest policy to existing eight-model plots'))
    return archive

METRICS = {
    'charge_success_rate': ('success_rate', 'Proportion of successfully charged EVs'),
    'total_ev_charging_net_profit': ('fcs_mcs_net_profit', 'Total net profit of FCSs and MCSs (CNY)'),
    'avg_fcs_idle_time_min': ('fcs_idle_time', 'Average FCS idle time (min)'),
    'avg_mcs_idle_time_min': ('mcs_idle_time', 'Average MCS idle time (min)'),
    'avg_mcs_movement_cost': ('mcs_cost', 'Average MCS movement cost (CNY/MCS)'),
    'avg_mcs_ev_charging_revenue': ('avg_mcs_charging_revenue', 'Average MCS charging sales revenue (CNY/MCS)'),
    'avg_ev_detour_distance_km': ('ev_detour_distance', 'Average EV charging detour (km/matched EV)'),
    'avg_ev_charging_delay_min': ('ev_waiting_time', 'Average EV matching wait (min)'),
}


def union(rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    return [{k: row.get(k) for k in fields} for row in rows]


def main():
    archive = backup_previous_plots()
    tables, figures = HERE / 'tables', HERE / 'figures'
    tables.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)
    all_evs = (300, 400, 500, 600, 700, *EVS)
    summaries, scenes, identities, inputs, directories = [], [], {}, {}, []
    for ev in all_evs:
        for model in MODELS:
            c = case(model=model, ev=ev, mcs=40)
            reused = ev <= 700 and model != MODEL
            d = previous_output(model, ev) if reused else output(c)
            if not reused and not completed(c):
                raise ValueError('Incomplete supplementary case')
            if not (d / 'completed.json').exists():
                raise ValueError('Incomplete historical case')
            rows = read_csv(d / 'scenarios.csv')
            assert [int(r['scenario_seed']) for r in rows] == SEEDS
            manifest = json.loads((d / 'manifest.json').read_text())
            expected_device = 'cpu' if model in RULES or (ev == 700 and model != MODEL) else 'cuda:0'
            assert manifest['device'] == expected_device
            paired = [(r['initial_world_sha256'], r['exogenous_sha256']) for r in rows]
            if ev in identities:
                assert identities[ev] == paired, (model, ev, 'initial states differ')
            identities[ev] = paired
            for row in rows:
                assert (int(row['num_ev']), int(row['num_mcs']), int(row['num_fcs']),
                        int(row['steps'])) == (ev, 40, 5, 200)
                row['avg_mcs_movement_cost'] = float(row['mcs_cost']) / 40
                n = float(row['detour_ev_count'])
                row['legacy_avg_ev_detour_distance_km'] = float(row['legacy_ev_detour_total_km']) / n if n else None
                row['inference_device'] = expected_device
                row['reused_previous_result'] = reused
            summary = dict(model=model, num_ev=ev, num_mcs=40, num_fcs=5, scenarios=100,
                inference_device=expected_device, reused_previous_result=reused,
                checkpoint_episode=rows[0]['checkpoint_episode'])
            for metric in (*METRICS, 'legacy_avg_ev_detour_distance_km',
                           'mcs_ev_charging_net_profit', 'fcs_ev_charging_profit'):
                values = [float(r[metric]) for r in rows if r[metric] not in ('', None)]
                summary[metric] = statistics.fmean(values) if values else None
            summaries.append(summary); scenes.extend(rows)
            directories.append(dict(model=model, ev=ev, directory=str(d),
                inference_device=expected_device, reused_previous_result=reused))
            for name in ('scenarios.csv', 'summary.json', 'manifest.json', 'completed.json'):
                inputs[str(d / name)] = sha(d / name)
    write_csv(tables / 'comparison_data.csv', summaries)
    write_json(tables / 'combined_summary.json', summaries)
    write_csv(tables / 'all_scenarios.csv', union(scenes))
    write_csv(tables / 'supplement_summary.csv', [r for r in summaries if r['num_ev'] in EVS])
    os.environ.setdefault('MPLCONFIGDIR', str(RUN / 'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#800080', '#1f77b4', '#e377c2', '#7f7f7f', '#2ca02c', '#ff7f0e', '#8c564b', '#17becf', '#d62728']
    markers = ['s', 'o', '^', 'v', 'D', 'P', 'X', 'h', '*']
    lookup = {(r['model'], r['num_ev']): r for r in summaries}
    plots = {}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'}):
        for metric, (stem, ylabel) in METRICS.items():
            fig, ax = plt.subplots(figsize=(9, 5.5), layout='constrained')
            for i, model in enumerate(MODELS):
                values = [lookup[model, ev][metric] for ev in all_evs]
                ax.plot(all_evs, [float('nan') if v is None else v for v in values],
                    color=colors[i], marker=markers[i], linestyle='-' if i == 0 else '--',
                    markerfacecolor='white', label=model, linewidth=1.8 if i == 0 else 1.3)
            ax.set_xlabel('Number of EVs'); ax.set_ylabel(ylabel)
            ax.set_xticks(all_evs); ax.grid(linestyle='--', alpha=.3)
            ax.legend(frameon=False, ncol=2, fontsize=8.5); ax.set_title('MCS=40, FCS=5')
            if metric == 'charge_success_rate':
                ax.set_ylim(top=1.)
            files = {}
            for suffix in ('png', 'svg'):
                p = figures / (stem + '_vs_evs.' + suffix)
                fig.savefig(p, dpi=300); files[p.name] = sha(p)
            plt.close(fig); plots[metric] = files
    assert all(sha(p) == digest for p, digest in inputs.items())
    write_json(HERE / 'results_manifest.json', dict(generated_at=now(), models=MODELS,
        ev_counts=all_evs, num_mcs=40, num_fcs=5, scenes_per_cell=100, seeds=SEEDS,
        new_scenarios=4100, reused_previous_scenarios=4000, total_scenarios=8100,
        fixedpoints_scenarios=900, previous_plots_archive=str(archive),
        plotting_source_sha256=sha(__file__), fixedpoints_checkpoint=json.loads((MODEL_DIR/'checkpoint_manifest.json').read_text()),
        environment='legacy_before_reset_fix', paired_initial_states_within_each_ev=True,
        new_learned_model_device='cuda:0', previous_ev700_device='cpu',
        inputs_sha256=inputs, case_directories=directories, plots=plots,
        metrics=list(METRICS), legacy_detour_preserved=True, previous_results_unchanged=True))
    print('COMBINED_EV300_1100_COMPARISON_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
