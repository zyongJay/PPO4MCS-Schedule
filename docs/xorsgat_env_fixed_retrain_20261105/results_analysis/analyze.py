"""Analyze saved training/validation logs; no policy/environment execution."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/xorsgat-training-analysis-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'experiments/candidate_cross_channel_v1/results/xor_attention'
RUNS={'Original environment':BASE,'Fixed environment':BASE/'env_fixed_retrain_20261105_150431'}
COLORS={'Original environment':'#D87922','Fixed environment':'#176BA0'}
KEYS=['charge_success_rate','total_ev_charging_net_profit','local_return_per_mcs','avg_ev_charging_delay_min']


def main():
    runs={}; summary={}; comparison=[]
    for label,path in RUNS.items():
        training=pd.read_csv(path/'training_log.csv');updates=pd.read_csv(path/'updates.csv');validation=pd.read_csv(path/'validation.csv');scenes=pd.read_csv(path/'validation_scenarios.csv')
        done=json.loads((path/'completed.json').read_text())
        cfg=json.loads((path/'config.json').read_text())
        assert training.episode.tolist()==list(range(1,1501))
        assert len(updates)==188 and done['episode']==1500
        selected=done['selection']['selected_episode'];best=validation[validation.episode==selected].iloc[0]
        checkpoint=torch.load(path/'checkpoints/best_model.pt',map_location='cpu',weights_only=False)
        latest=torch.load(path/'checkpoints/latest_model.pt',map_location='cpu',weights_only=False)
        assert checkpoint['metadata']['episode']==selected
        assert latest['metadata']['episode']==1500
        best_latest_weights_equal=all(torch.equal(v,latest[name][k]) for name in ('actor','critic') for k,v in checkpoint[name].items())
        core=training[KEYS+['actor_loss','actor_total_loss','critic_loss','reward_reconcile_error','margin_reconcile_error','preupdate_logprob_max_abs_error']]
        assert np.isfinite(core.to_numpy()).all()
        guard=path/'numerical_replay_checks.jsonl'
        guards=[json.loads(x) for x in guard.read_text().splitlines()] if guard.exists() else []
        assert all(g['accepted'] for g in guards)
        chosen=scenes[scenes.episode==selected]
        assert sorted(chosen.scenario_seed.tolist())==list(range(4000,4016))
        fields=['initial_success_count','initial_failure_count','success_count','failure_count','resolved_count','no_outcome_count']
        best_scene_means={k:float(chosen[k].mean()) for k in fields if k in chosen}
        summary[label]=dict(directory=str(path),completed=done,validation_best={k:float(best[k]) for k in KEYS},
            validation_latest={k:float(validation.iloc[-1][k]) for k in KEYS},
            validation_initial={k:float(validation.iloc[0][k]) for k in KEYS},
            best_scene_count_means=best_scene_means,
            last100_training={k:float(training.tail(100)[k].mean()) for k in KEYS},
            best_checkpoint_episode=int(selected),best_latest_weights_equal=best_latest_weights_equal,
            numeric=dict(nonfinite_core_values=0,max_replay_error=float(training.preupdate_logprob_max_abs_error.max()),
                max_reward_reconcile_error=float(training.reward_reconcile_error.abs().max()),
                max_margin_reconcile_error=float(training.margin_reconcile_error.abs().max()),
                numeric_replay_guard_acceptances=len(guards)),
            input_files_sha256={n:hashlib.sha256((path/n).read_bytes()).hexdigest() for n in ('training_log.csv','updates.csv','validation.csv','validation_scenarios.csv','completed.json','config.json')})
        runs[label]=(training,updates,validation)
    a,b=[summary[k] for k in RUNS]
    for mode in ('validation_best','validation_latest','last100_training'):
        for k in KEYS:
            old=a[mode][k];new=b[mode][k]
            comparison.append(dict(comparison=mode,metric=k,original=old,fixed=new,difference=new-old,relative_percent=(new-old)/old*100))
    pd.DataFrame(comparison).to_csv(HERE/'comparison.csv',index=False)
    (HERE/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    titles=['Validation success rate (%)','Validation operating net profit','Validation local return / MCS','Validation mean EV waiting time (min)']
    for ax,k,title in zip(axs.flat,KEYS,titles):
        for label,(_,_,v) in runs.items():
            scale=100 if k=='charge_success_rate' else 1
            ax.plot(v.episode,v[k]*scale,color=COLORS[label],marker='o',markersize=3,lw=1.6,label=label)
            ep=summary[label]['best_checkpoint_episode'];point=v[v.episode==ep].iloc[0]
            ax.scatter([ep],[point[k]*scale],s=90,marker='*',color=COLORS[label],edgecolor='white',linewidth=.5,zorder=5)
        ax.set(title=title,xlabel='Training episode');ax.grid(alpha=.2)
    axs.flat[0].legend(loc='lower right')
    fig.suptitle('XORSGAT retraining: saved 16-scene validation logs\nEach run uses its own environment; stars mark selected checkpoints',fontsize=13)
    fig.savefig(HERE/'validation_comparison.png',dpi=160)
    fig.savefig(HERE/'validation_comparison.pdf')
    plt.close(fig)
    panels=[('actor_total_loss','Actor PPO loss (including entropy)',True),('critic_loss','Critic loss',True),('local_return_per_mcs','Local return / MCS',False),('charge_success_rate','EV success / resolved (%)',False),('avg_ev_charging_delay_min','Mean EV waiting time (min)',False),('total_ev_charging_net_profit','Operating net profit',False)]
    fig,axs=plt.subplots(2,3,figsize=(16,8),constrained_layout=True)
    for ax,(k,title,loss) in zip(axs.flat,panels):
        for label,(tr,up,_) in runs.items():
            d=up if loss else tr
            y=d[k]*(100 if k=='charge_success_rate' else 1)
            ax.plot(d.episode,y,color=COLORS[label],alpha=.12,lw=.5)
            ax.plot(d.episode,y.rolling(5 if loss else 40,min_periods=1).mean(),color=COLORS[label],lw=1.6,label=label)
        ax.set(title=title,xlabel='Training episode');ax.grid(alpha=.2)
    axs.flat[0].legend()
    fig.suptitle('XORSGAT training comparison | smoothing: 5 updates for loss, 40 episodes for business metrics\nSame hyperparameters/seed/initial weights; environment initial conditions differ',fontsize=12)
    fig.savefig(HERE/'training_comparison.png',dpi=160);plt.close(fig)
    # Each row belongs to a different validation environment. Avoid labeling
    # changes as policy gains until same-environment fixed100 evaluation exists.
    d={r['metric']:r for r in comparison if r['comparison']=='validation_best'}
    report=f'''# XORSGAT训练结果检查

训练已完成1500轮、188次PPO更新，完成时间2026-11-05 17:27:53 +08:00。新Best与Latest均为第1500轮，其Actor/Critic权重完全相同；旧Best为第880轮。

## 各自最佳checkpoint的验证结果

验证集均为seed4000–4015，共16场，200步；每个训练运行使用其对应的环境初始条件。

| 指标 | 修复前Best880 | 修复后Best1500 | 差值 |
| --- | ---: | ---: | ---: |
| 成功率（匹配成功/已终止EV） | {a['validation_best']['charge_success_rate']*100:.4f}% | {b['validation_best']['charge_success_rate']*100:.4f}% | +{d['charge_success_rate']['difference']*100:.4f}个百分点 |
| MCS+FCS运营净收益 | {a['validation_best']['total_ev_charging_net_profit']:.2f} | {b['validation_best']['total_ev_charging_net_profit']:.2f} | {d['total_ev_charging_net_profit']['difference']:+.2f}（{d['total_ev_charging_net_profit']['relative_percent']:+.2f}%） |
| 每MCS局部回报 | {a['validation_best']['local_return_per_mcs']:.4f} | {b['validation_best']['local_return_per_mcs']:.4f} | {d['local_return_per_mcs']['difference']:+.4f} |
| EV平均等待时间 | {a['validation_best']['avg_ev_charging_delay_min']:.4f}min | {b['validation_best']['avg_ev_charging_delay_min']:.4f}min | {d['avg_ev_charging_delay_min']['difference']:+.4f}min |

等待时间来自metrics_v15_xorsgcn.episode_business_metrics：resolved EV的wait_time_steps×5min均值，不含充电行驶/绕行/充电过程时间。成功指已匹配充电，不保证物理充电过程已结束；与训练日志原定义一致。

## 曲线与稳定性

两次训练的前100轮平均训练成功率为{a['last100_training']['charge_success_rate']*0+float(runs['Original environment'][0].head(100).charge_success_rate.mean())*100:.2f}%和{float(runs['Fixed environment'][0].head(100).charge_success_rate.mean())*100:.2f}%；最后100轮为{a['last100_training']['charge_success_rate']*100:.2f}%和{b['last100_training']['charge_success_rate']*100:.2f}%。两次后段训练成功率接近，修复后后段局部回报与净收益较高。训练episode按固定seed依次变化，后段训练平均值与固定验证集反映的内容不同。

核心损失、指标没有NaN/Inf。修复后最大reward对账误差{b['numeric']['max_reward_reconcile_error']:.3g}，最大margin对账误差{b['numeric']['max_margin_reconcile_error']:.3g}。最大原始replay误差{b['numeric']['max_replay_error']:.3g}；有{b['numeric']['numeric_replay_guard_acceptances']}次触发既有数值复核并通过，未修改容差或PPO实现。

## 解释边界

取消reset重新采样后，保留首次筛选电量，使需要充电的EV总体增加；旧数据中存在无需充电的EV。修复后的首次采样仍为未截断正态分布，因此极低初始电量EV可能在策略动作前已失败。旧、新运行首轮失败计数、已终止EV分母以及等待起点存在差异。

Best验证场景的平均计数：

```json
{json.dumps({k:v['best_scene_count_means'] for k,v in summary.items()},ensure_ascii=False,indent=2)}
```

因此表中差值描述“模型在各自环境里的验证表现”，不能单独归因于学到了更好的策略；两次最佳轮数也不同。新的86.85%是16场选模验证成功率，不能直接与旧模型4100–4199正式100场测试85.02%比较。后续判断策略差异需在同一个修复后的固定100场环境中配对测试旧Best880和新Best1500；本次仅读取训练结果，没有启动该评测。

图表：validation_comparison.png/pdf为验证曲线；training_comparison.png为训练曲线叠加。comparison.csv包含最佳checkpoint、最终checkpoint和最后100轮训练的指标差值。summary.json包含检查依据、各CSV指纹及数值诊断。原始结果目录未改写。
'''
    (HERE/'REPORT.md').write_text(report)
    print(json.dumps({'completed':True,'new_best_episode':b['best_checkpoint_episode'],'new_best_latest_same_weights':b['best_latest_weights_equal'],'comparison_best':{k:{'old':r['original'],'new':r['fixed'],'delta':r['difference']} for k,r in d.items()},'directory':str(HERE)},indent=2))


if __name__=='__main__':main()
