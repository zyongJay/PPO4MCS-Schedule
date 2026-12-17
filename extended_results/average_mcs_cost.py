"""Redraw active MCS-cost figures from saved scenes; never run a simulation.

The original mcs_cost remains fleet total. Derived CSVs and figure manifests
explicitly use avg_mcs_movement_cost = mcs_cost / num_mcs. Re-running is safe:
always divide original scene totals, never previously normalized plot values.
Historical source snapshots/archived figures are intentionally not modified.
"""
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
OURS = BASE / 'xor_attention_candidate_cross_channel'
METRIC = 'avg_mcs_movement_cost'
YLABEL = 'Average MCS movement cost (CNY/MCS)'
FORMULA = 'per scene: avg_mcs_movement_cost = original fleet-total mcs_cost / actual num_mcs; then equally average scenes'
SEEDS = list(range(4100, 4200))
COLORS = ['#800080', '#1f77b4', '#e377c2', '#7f7f7f', '#2ca02c', '#ff7f0e', '#8c564b']
MARKERS = ['s', 'o', '^', 'v', 'D', 'P', 'X']
HATCHES = ['////', '\\\\', 'xxxx', '----', '||||']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def read_json(path): return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def per_mcs(total, count):
    total, count = float(total), float(count)
    if not math.isfinite(total) or total < 0 or not math.isfinite(count) or count <= 0 or not count.is_integer():
        raise ValueError('Invalid fleet cost or actual fleet size')
    return total / count


def targets():
    """Enumerate every current cost chart, excluding frozen/archived outputs."""
    result = []
    for policy in ('Static', 'Random'):
        path = BASE / policy / 'plots_manifest.json'; m = read_json(path)
        cells = [(str(n), ev, BASE/policy/f'result_5_{n}_{ev}')
                 for n in m['mcs_counts'] for ev in m['ev_counts']]
        result.append(dict(name=policy, manifest=path, cells=cells, variant='legacy_scale',
                           xlabel='Number of EVs', stem='mcs_cost_vs_evs', values_key='values_by_mcs'))
    path = OURS/'business_plots_manifest.json'; m = read_json(path)
    cells = [(str(n), ev, OURS/f'result_5_{n}_{ev}') for n in m['mcs_counts'] for ev in m['ev_counts']]
    result.append(dict(name='OURS_legacy_scale', manifest=path, cells=cells, variant='legacy_scale',
                       xlabel='Number of EVs', stem='mcs_cost_vs_evs', values_key='values_by_mcs'))
    path = BASE/'comparison_among_models/plots_manifest.json'; m = read_json(path)
    if m.get('schema')=='seven_policy_comparison_v1':
        cells = [(v['series'],v['x'],BASE/v['directory']) for v in m['case_directories']]
        name,variant='canonical_seven_models','models'
    else:
        cells = [(model, ev, BASE/spec['folder']/f'result_5_{m["num_mcs"]}_{ev}')
                 for model,spec in m['styles'].items() for ev in m['ev_counts']]
        name,variant='legacy_three_models','legacy_models'
    result.append(dict(name=name, manifest=path, cells=cells, variant=variant,
                       xlabel='Number of EVs', stem='mcs_cost_vs_evs', values_key='values_by_model'))
    path = OURS/'electricity_distribution_sensitivity/plots_manifest.json'; m = read_json(path)
    cells = [(str(sd), mu, path.parent/f'result_mean_{mu}_std_{sd}')
             for sd in m['deviation_values'] for mu in m['mean_values']]
    result.append(dict(name='OURS_legacy_electricity', manifest=path, cells=cells, variant='legacy_bars',
                       xlabel=m['x_label'], stem='mcs_cost_vs_mean_electricity', values_key='values_by_deviation'))
    plan = read_json(BASE/'evaluation_v2/plan.json')
    for group in ('models', 'scale', 'electricity', 'waiting', 'energy_threshold'):
        # The canonical comparison already covers these policies; do not make
        # a second models_* copy of the exact same cost figure.
        if group=='models' and read_json(BASE/'comparison_among_models/plots_manifest.json').get('schema')=='seven_policy_comparison_v1':
            continue
        parent = BASE/'comparison_among_models' if group=='models' else OURS/'metrics_v2'/group
        xkey = 'ev' if group in ('models','scale') else 'wait' if group=='waiting' else 'mean'
        skey = 'model' if group=='models' else 'std' if group=='electricity' else 'low' if group=='energy_threshold' else 'mcs'
        comparison = read_json(parent/f'{group}_plots_manifest.json') if group in ('models','waiting') else {}
        if comparison.get('case_directories'):
            cells = [(v['series'],v['x'],BASE/v['directory']) for v in comparison['case_directories']]
        else:
            cells = [(str(v['case'][skey]),v['case'][xkey],Path(v['directory'])) for v in plan['views'][group]]
        xlabel = 'Number of EVs' if xkey=='ev' else 'Maximum charging delay(min)' if xkey=='wait' else 'Average residual electricity of EVs(kwh)'
        suffix = 'vs_evs' if xkey=='ev' else 'vs_maximum_charging_delay' if xkey=='wait' else 'vs_mean_electricity'
        result.append(dict(name='v2_'+group, manifest=parent/f'{group}_plots_manifest.json', cells=cells,
                           variant=group, xlabel=xlabel, stem=('models_' if group=='models' else '')+'mcs_cost_'+suffix,
                           values_key='values'))
    return result


def load_cell(folder, protected, cache):
    if folder in cache: return cache[folder]
    summary, done = read_json(folder/'summary.json'), read_json(folder/'completed.json')
    if summary['scenarios']!=100 or done['scenarios']!=100: raise ValueError('Incomplete source cell')
    with (folder/'scenarios.csv').open(newline='') as stream: rows = list(csv.DictReader(stream))
    if [int(r['scenario_seed']) for r in rows]!=SEEDS: raise ValueError('Unexpected fixed scenes')
    case = summary.get('case', {})
    count = int(case.get('mcs', summary.get('num_mcs', 0)))
    if count<=0 or any(int(r['num_mcs'])!=count or int(r['steps'])!=200 for r in rows):
        raise ValueError('Wrong persisted fleet size/horizon')
    totals = [float(r['mcs_cost']) for r in rows]
    means = [per_mcs(v,count) for v in totals]
    if not math.isclose(statistics.fmean(totals),summary['mcs_cost'],rel_tol=0,abs_tol=1e-8):
        raise ValueError('Raw scene/summary cost mismatch')
    average = per_mcs(summary['mcs_cost'],count)
    if not math.isclose(statistics.fmean(means),average,rel_tol=0,abs_tol=1e-8):
        raise ValueError('Per-scene division and summary division disagree')
    for name in ('scenarios.csv','summary.json','summary.csv','manifest.json','completed.json'):
        p = folder/name
        if p.exists(): protected[str(p.relative_to(BASE))] = sha(p)
    result = dict(count=count, summary=summary, rows=rows, average=average,
                  total=summary['mcs_cost'], std=statistics.pstdev(means))
    cache[folder] = result
    return result


def render(spec, protected, cache):
    import matplotlib.pyplot as plt
    import numpy as np
    path = spec['manifest']; manifest = read_json(path)
    old = manifest['metrics'].get('mcs_cost')
    previous = old or manifest['metrics'].get(METRIC)
    if previous is None: raise ValueError('Missing plot cost metric')
    raw_points = previous[spec['values_key']] if old else previous['source_total_values']
    groups, records, scenes = {}, [], []
    for series,x,folder in spec['cells']:
        cell = load_cell(folder,protected,cache)
        groups.setdefault(series,{})[x] = cell
        summary, case = cell['summary'],cell['summary'].get('case',{})
        metadata = dict(series=series,x=x,num_mcs=cell['count'],
            num_ev=case.get('ev',summary.get('num_ev')),
            source_cell=str(folder.relative_to(BASE)),
            checkpoint_episode=summary.get('checkpoint_episode',read_json(folder/'manifest.json').get('checkpoint_episode')))
        records.append(dict(**metadata,scenarios=100,mcs_cost=cell['total'],
            avg_mcs_movement_cost=cell['average'],avg_mcs_movement_cost_std_across_scenarios=cell['std']))
        for row in cell['rows']:
            scenes.append(dict(**metadata,scenario_seed=int(row['scenario_seed']),mcs_cost=float(row['mcs_cost']),
                               avg_mcs_movement_cost=per_mcs(row['mcs_cost'],cell['count'])))
    # Match the original legend order, not the incidental plan iteration order.
    groups = {name:groups[name] for name in raw_points}
    points, totals, counts = {}, {}, {}
    for series,cells in groups.items():
        xs = sorted(cells)
        totals[series] = [cells[x]['total'] for x in xs]
        if len(raw_points[series])!=len(xs) or any(not math.isclose(a,b,rel_tol=0,abs_tol=1e-8)
                                                  for a,b in zip(totals[series],raw_points[series])):
            raise ValueError('Original plot differs from source scene data')
        points[series] = [cells[x]['average'] for x in xs]
        counts[series] = [cells[x]['count'] for x in xs]
    variant = spec['variant']; bars = variant in ('electricity','legacy_bars')
    legacy = variant.startswith('legacy')
    size = (8.6,5.7) if variant=='legacy_bars' else (7.4,4.8) if legacy else (8.5,5.3)
    style = {'font.family':'DejaVu Serif' if variant=='legacy_bars' else 'DejaVu Sans',
             'font.size':11 if legacy else 10,'figure.facecolor':'white','axes.facecolor':'white',
             'svg.hashsalt':'average-mcs-movement-cost-v1'}
    if legacy and not bars: style.update({'axes.spines.top':False,'axes.spines.right':False})
    if variant=='legacy_bars':
        style.update({'hatch.linewidth':.8,'axes.edgecolor':'#5c4938','xtick.color':'#5c4938',
                      'ytick.color':'#5c4938','text.color':'#5c4938','axes.labelcolor':'#5c4938'})
    with plt.rc_context(style):
        fig,ax = plt.subplots(figsize=size,layout='constrained')
        for index,(series,cells) in enumerate(groups.items()):
            xs = sorted(cells); ys = points[series]
            if bars:
                positions=np.arange(len(xs))+(index-2)*.15
                ax.bar(positions,ys,width=.15,facecolor='white',edgecolor='#66523f',hatch=HATCHES[index],
                       label=f'Deviation={series} kwh')
            elif variant in ('legacy_scale','legacy_models'):
                line = dict(manifest['styles'][series]);line.pop('folder',None)
                ax.plot(xs,ys,**line,linewidth=1.5,markersize=6.5,markerfacecolor='white',
                        label=series if variant=='legacy_models' else f'M={series}',clip_on=False)
            else:
                label=series if variant=='models' else f'Threshold={series} kWh' if variant=='energy_threshold' else f'M={series}'
                ax.plot(xs,ys,color=COLORS[index],marker=MARKERS[index],linestyle='-' if index==0 else '--',
                        markerfacecolor='white',linewidth=1.8 if variant=='models' and index==0 else 1.3,
                        markersize=5,label=label,clip_on=False)
        ax.set_xlabel(spec['xlabel']);ax.set_ylabel(YLABEL)
        if bars:
            ax.set_xticks(np.arange(len(xs)),[str(x) for x in xs]);ax.set_xlim(-.55,len(xs)-.45)
            ax.set_ylim(bottom=0,top=max(.1,max(y for ys in points.values() for y in ys)*1.42))
            if variant=='legacy_bars': ax.tick_params(direction='in',top=True,right=True)
        else:
            ax.set_xticks(xs);ax.set_xlim(min(xs),max(xs));ax.grid(True,axis='both',linestyle='--',linewidth=.6,alpha=.3)
        if variant=='legacy_models': ax.set_title('MCS = 30, FCS = 5',fontsize=11)
        ax.legend(frameon=False,fontsize=8.5 if not legacy else 10,ncol=2 if variant=='models' else 1)
        files={}
        for extension in ('png','svg'):
            output=path.parent/(spec['stem']+'.'+extension)
            fig.savefig(output,dpi=300,metadata={'Date':None} if extension=='svg' else None)
            files[output.name]=sha(output)
        plt.close(fig)
    data = path.parent/(spec['stem']+'_data.csv'); raw = path.parent/(spec['stem']+'_scenarios.csv')
    write_csv(data,records);write_csv(raw,scenes)
    if old:
        manifest.setdefault('mcs_cost_total_plot_before_normalization',old)
        del manifest['metrics']['mcs_cost']
    entry=dict(ylabel=YLABEL,definition=FORMULA,source_metric='mcs_cost',plotted_metric=METRIC,
               source_total_values=totals,num_mcs_by_series=counts,files=files,
               derived_tables_sha256={data.name:sha(data),raw.name:sha(raw)})
    entry[spec['values_key']]=points
    manifest['metrics'][METRIC]=entry
    manifest['mcs_cost_postprocessing']=dict(source=str(Path(__file__).relative_to(BASE)),source_sha256=sha(__file__),
                                            normalization=FORMULA,original_cell_data_unchanged=True)
    write_json(path,manifest)
    print('AVERAGE_COST_PLOT_COMPLETE '+spec['name'],flush=True)
    return dict(name=spec['name'],manifest=str(path.relative_to(BASE)),files={
        str((path.parent/name).relative_to(BASE)):digest for name,digest in files.items()},
        derived_tables={str(p.relative_to(BASE)):sha(p) for p in (data,raw)},cells=len(records))


def main():
    specs=targets()
    excluded={'previous_outputs','source_history','source_snapshot','best880_source_snapshot',
              'source_revisions','prior_metric_attempts','history'}
    active={p for p in BASE.rglob('*mcs_cost*.png') if not any(part in excluded for part in p.relative_to(BASE).parts)}
    expected={s['manifest'].parent/(s['stem']+'.png') for s in specs}
    if active!=expected: raise ValueError('Unexpected active cost figures: '+str(active^expected))
    protected,cache={},{}
    for spec in specs:
        for _,_,folder in spec['cells']:load_cell(folder,protected,cache)
    other_images={str(p.relative_to(BASE)):sha(p) for p in BASE.rglob('*') if p.suffix in ('.png','.svg')
                  and not any(part in excluded for part in p.relative_to(BASE).parts)
                  and 'mcs_cost' not in p.name}
    with tempfile.TemporaryDirectory(prefix='average-mcs-cost-mpl-') as cache_dir:
        os.environ.setdefault('MPLCONFIGDIR',cache_dir)
        import matplotlib
        matplotlib.use('Agg')
        outputs=[render(s,protected,cache) for s in specs]
    if any(sha(BASE/p)!=digest for p,digest in protected.items()): raise ValueError('Original test data changed')
    if any(sha(BASE/p)!=digest for p,digest in other_images.items()): raise ValueError('Unrelated figure changed')
    # Keep the older top-level image inventory consistent for its three models.
    inventory=BASE/'plots_refresh_manifest.json'
    if inventory.exists():
        meta=read_json(inventory)
        for output in outputs:
            for rel,digest in output['files'].items():
                p=Path(rel)
                if len(p.parts)==2 and p.parts[0] in meta.get('outputs',{}):
                    previous=meta['outputs'][p.parts[0]].get(p.name)
                    meta['outputs'][p.parts[0]][p.name]=dict(sha256=digest,bytes=(BASE/p).stat().st_size) if isinstance(previous,dict) else digest
        meta['mcs_cost_display']=dict(metric=METRIC,ylabel=YLABEL,normalization=FORMULA,
                                       latest_refresh='mcs_cost_average_refresh.json')
        write_json(inventory,meta)
    report=dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        metric=METRIC,ylabel=YLABEL,normalization=FORMULA,figures=len(outputs),image_files=2*len(outputs),
        raw_cells=len(cache),raw_scenes=sum(len(c['rows']) for c in cache.values()),
        original_cell_data_sha256=protected,original_cell_data_unchanged=True,
        unrelated_figure_sha256=other_images,unrelated_figures_unchanged=True,
        outputs=outputs,plotting_only=True,no_new_evaluation=True,no_training=True,
        archived_figures_and_source_snapshots_unchanged=True,source_sha256=sha(__file__))
    write_json(BASE/'mcs_cost_average_refresh.json',report)
    print('ALL_MCS_COST_FIGURES_AVERAGED '+str(len(outputs)),flush=True)


if __name__=='__main__':main()
