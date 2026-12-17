"""Read-only paired analysis of completed old-environment comparison results."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/tmc-analysis-20261113-mpl')
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
COMPARISON=ROOT.parent
PROJECT=COMPARISON.parents[1]
SOURCES={10:(COMPARISON/'comparison_data.csv',COMPARISON/'models_all_scenarios.csv'),40:(COMPARISON/'ev800_1100_mcs40_fcs5_gpu/tables/comparison_data.csv',COMPARISON/'ev800_1100_mcs40_fcs5_gpu/tables/all_scenarios.csv')}
METRICS=['charge_success_rate','total_ev_charging_net_profit','avg_fcs_idle_time_min','avg_mcs_idle_time_min','avg_mcs_movement_cost','avg_mcs_ev_charging_revenue','avg_ev_detour_distance_km','avg_ev_charging_delay_min']
DETAILS=['success_count','failure_count','no_outcome_count','normal_ev_count','mcs_success_count','fcs_success_count','mcs_ev_charging_profit','fcs_ev_charging_profit','mcs_nonservice_movement_cost','mcs_ev_charging_net_profit','mcs_ev_charging_revenue','avg_success_ev_charging_delay_min','avg_failed_ev_charging_delay_min']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
inputs={str(p):sha(p) for paths in SOURCES.values() for p in paths}
BASE='XORSGAT'
rng=np.random.default_rng(20261113)
# Multinomial weights implement paired nonparametric bootstrap of 100 scenes.
weights=rng.multinomial(100,np.full(100,.01),size=5000)/100
paired=[];means=[];winners=[];pareto=[];audits=[];all_raw=[]
for mcs,(summary_path,raw_path) in SOURCES.items():
 summary=pd.read_csv(summary_path);raw=pd.read_csv(raw_path)
 assert set(raw.num_mcs)=={mcs} and set(raw.num_fcs)=={5}
 raw['avg_mcs_movement_cost']=raw.mcs_cost/mcs
 for ev,cell in raw.groupby('num_ev',sort=True):
  groups={m:g.sort_values('scenario_seed').reset_index(drop=True) for m,g in cell.groupby('model')}
  base=groups[BASE]
  assert base.scenario_seed.tolist()==list(range(4100,4200))
  for model,g in groups.items():
   assert g.scenario_seed.tolist()==base.scenario_seed.tolist()
   for key in ['initial_world_sha256','exogenous_sha256']:
    assert g[key].tolist()==base[key].tolist(),(mcs,ev,model,key)
   assert set(g.steps)=={200}
   row=summary[(summary.model==model)&(summary.num_ev==ev)].iloc[0]
   for metric in METRICS:
    assert abs(g[metric].mean()-row[metric])<1e-8,(mcs,ev,model,metric)
   assert np.max(np.abs(g.mcs_ev_charging_profit+g.fcs_ev_charging_profit-g.mcs_nonservice_movement_cost-g.total_ev_charging_net_profit))<1e-7
   record=dict(mcs=mcs,ev=int(ev),model=model,scenes=len(g))
   record.update({k:float(g[k].mean()) for k in METRICS+DETAILS})
   record['mcs_sales_per_booked_order']=record['mcs_ev_charging_revenue']/record['mcs_success_count']
   means.append(record)
   if model==BASE:continue
   differences=base[METRICS].to_numpy()-g[METRICS].to_numpy()
   draws=weights@differences
   limits=np.quantile(draws,[.025,.975],axis=0)
   for i,metric in enumerate(METRICS):
    scale=100 if metric=='charge_success_rate' else 1
    paired.append(dict(mcs=mcs,ev=int(ev),competitor=model,metric=metric,ours_mean=float(base[metric].mean())*scale,competitor_mean=float(g[metric].mean())*scale,ours_minus_competitor=float(differences[:,i].mean())*scale,ci95_low=float(limits[0,i])*scale,ci95_high=float(limits[1,i])*scale,bootstrap_resamples=5000,bootstrap_seed=20261113,unit='percentage_points' if metric=='charge_success_rate' else 'original_metric_unit'))
  selected=summary[summary.num_ev==ev]
  winners.append(dict(mcs=mcs,ev=int(ev),success_leader=selected.loc[selected.charge_success_rate.idxmax(),'model'],profit_leader=selected.loc[selected.total_ev_charging_net_profit.idxmax(),'model'],wait_leader=selected.loc[selected.avg_ev_charging_delay_min.idxmin(),'model'],detour_leader=selected.loc[selected.avg_ev_detour_distance_km.idxmin(),'model']))
  for _,row in selected.iterrows():
   dominated=selected[(selected.charge_success_rate>=row.charge_success_rate-1e-12)&(selected.total_ev_charging_net_profit>=row.total_ev_charging_net_profit-1e-9)&((selected.charge_success_rate>row.charge_success_rate+1e-12)|(selected.total_ev_charging_net_profit>row.total_ev_charging_net_profit+1e-9))]
   pareto.append(dict(mcs=mcs,ev=int(ev),model=row.model,pareto_success_profit=dominated.empty))
  audits.append(dict(mcs=mcs,ev=int(ev),models=len(groups),scenarios_per_model=100,paired_initial_states=True,profit_ledger_reconciled=True))
 raw['analysis_mcs']=mcs;all_raw.append(raw)
pd.DataFrame(means).to_csv(ROOT/'mechanism_metrics.csv',index=False)
pd.DataFrame(paired).to_csv(ROOT/'paired_vs_xorsgat.csv',index=False)
pd.DataFrame(winners).to_csv(ROOT/'leaders_by_load.csv',index=False)
pd.DataFrame(pareto).to_csv(ROOT/'pareto_success_profit.csv',index=False)
frame=pd.DataFrame(means)
summary=[]
for (mcs,model),g in frame.groupby(['mcs','model']):
 wr=[r for r in winners if r['mcs']==mcs]
 summary.append(dict(mcs=int(mcs),model=model,load_points=len(g),success_leading_points=sum(x['success_leader']==model for x in wr),profit_leading_points=sum(x['profit_leader']==model for x in wr),mean_success_pct=g.charge_success_rate.mean()*100,mean_profit=g.total_ev_charging_net_profit.mean()))
pd.DataFrame(summary).to_csv(ROOT/'descriptive_model_summary.csv',index=False)
# Evidence figure: differences, and ledger components at light/heavy load.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
labels={'handcrafted(4prior)':'NodeOnly (4prior)','gat-mappo':'GAT-MAPPO','Static':'Static'}
colors={'handcrafted(4prior)':'#e377c2','gat-mappo':'#1f77b4','Static':'#7f7f7f'}
pf=pd.DataFrame(paired)
with plt.rc_context({'font.family':'DejaVu Sans','font.size':10}):
 fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
 for ax,metric,title in [(axes[0,0],'charge_success_rate','XORSGAT minus baseline success (pp)'),(axes[0,1],'total_ev_charging_net_profit','XORSGAT minus baseline net profit (CNY)')]:
  for model,label in labels.items():
   g=pf[(pf.mcs==40)&(pf.competitor==model)&(pf.metric==metric)]
   ax.plot(g.ev,g.ours_minus_competitor,label=label,marker='o',color=colors[model])
  ax.axhline(0,color='black',lw=.8);ax.set(title=title,xlabel='Number of EVs, MCS=40, FCS=5');ax.grid(alpha=.2);ax.legend()
 models=['XORSGAT','handcrafted(4prior)','Static']
 vals=[frame[(frame.mcs==40)&(frame.ev==ev)&(frame.model==model)].iloc[0] for ev in [300,1100] for model in models]
 ticks=[f'{"NodeOnly" if v.model=="handcrafted(4prior)" else v.model}\nEV{v.ev}' for v in vals]
 positions=np.arange(6);a=axes[1,0]
 a.bar(positions,[v.mcs_ev_charging_net_profit for v in vals],label='MCS EV-service net profit',color='#9467bd')
 a.bar(positions,[v.fcs_ev_charging_profit for v in vals],bottom=[v.mcs_ev_charging_net_profit for v in vals],label='FCS EV-service profit',color='#ffbb78')
 a.set(xticks=positions,xticklabels=ticks,title='Profit components (CNY/scene)');a.legend(fontsize=9)
 a=axes[1,1];a.bar(positions-.17,[v.mcs_success_count for v in vals],width=.34,label='MCS booked EVs',color='#9467bd');a.bar(positions+.17,[v.fcs_success_count for v in vals],width=.34,label='FCS booked EVs',color='#ffbb78');a.set(xticks=positions,xticklabels=ticks,title='Provider assignment counts (EVs/scene)');a.legend(fontsize=9)
 for suffix in ['png','pdf']:fig.savefig(ROOT/('mechanism_evidence.'+suffix),dpi=180)
 plt.close(fig)
assert all(sha(Path(p))==h for p,h in inputs.items())
manifest=dict(source_sha256=inputs,script_sha256=sha(Path(__file__)),cells=len(means),scene_records=sum(len(r) for r in all_raw),paired_intervals=len(paired),audits=audits,method='within-cell paired scene bootstrap; 5000 replicates; percentile95%; no training-seed uncertainty',bootstrap_seed=20261113,all_input_files_unchanged=True,scope='old checkpoint/old physical environment; MCS10 seven models; MCS40 nine models',notes=['No new simulation or training.','MCS40 includes original-fixedpoints variant; it changes the action representation and training objective.','CPU/GPU differ at historical EV700; cross-EV slope interpretation is descriptive.','Confidence intervals are pointwise and unadjusted for multiple comparisons.'])
(ROOT/'analysis_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(cells=len(means),scene_records=manifest['scene_records'],paired_intervals=len(paired),inputs_unchanged=True),ensure_ascii=False))
print(pd.DataFrame(winners).to_string(index=False))
print('MODEL SUMMARY\n',pd.DataFrame(summary).to_string(index=False))
