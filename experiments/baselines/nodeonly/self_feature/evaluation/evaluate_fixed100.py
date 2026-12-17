"""Frozen NodeOnly self-feature checkpoint evaluation, expanded business KPIs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
import argparse
import csv
import json
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch
from experiments.baselines.nodeonly.self_feature.runtime import activated, OUTPUT, source_hashes
from experiments.baselines.nodeonly.inference import InferenceAgent, InferenceEngine
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.common.evaluation import (
    FIXED_SEEDS, validate_scenes, append_csv, write_json, sha256, now)
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import (
    MovementCost, business_metrics, METRICS, PRIMARY, PROFIT_PARTS, DEFINITIONS)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]


def evaluator_hashes():
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(HERE.glob('*.py'))}


def reference_scenes():
    """Pair initial worlds with the two completed rule-baseline experiments."""
    references = {}
    for family in ('static','random'):
        p = ROOT / f'experiments/baselines/{family}/results/formal_seeds4100_4199_20261022/scenarios.csv'
        if p.exists():
            rows = list(csv.DictReader(p.open()))
            if [int(r['scenario_seed']) for r in rows] != list(FIXED_SEEDS):
                raise ValueError('Invalid reference scene seeds')
            references[family] = {int(r['scenario_seed']):r['initial_world_sha256'] for r in rows}
    return references


def report(output, summaries):
    names = [('charge_success_rate','EV充电成功率','%'),
             ('total_ev_charging_net_profit','MCS+FCS充电总净收益','元/场景'),
             ('avg_ev_charging_delay_min','EV平均匹配等待时长','分钟/EV'),
             ('avg_mcs_idle_time_min','MCS平均累计空闲时长','分钟/辆'),
             ('avg_fcs_idle_time_min','FCS平均累计完全空闲时长','分钟/站'),
             ('mcs_cost','MCS实际移动总成本','元/场景'),
             ('mcs_ev_charging_profit','MCS服务订单收益','元/场景'),
             ('fcs_ev_charging_profit','FCS对EV服务订单收益','元/场景'),
             ('mcs_nonservice_movement_cost','MCS预调度及补电行驶成本','元/场景')]
    lines = ['# NodeOnly self-feature: fixed100 business evaluation','',
             '固定种子4100–4199，每场景200步。仅Actor贪心推理，四项统计屏蔽；不计算reward或Critic。',
             'latest为第1500轮；best按训练验证集预先选定，测试集不参与选点。',
             '下表为100场景等权平均±场景间标准差（ddof=0）。','',
             '| 指标 | 单位 | '+' | '.join(f"{s['checkpoint_kind']}（第{s['checkpoint_episode']}轮）" for s in summaries)+' |',
             '|---|---|'+'---:|'*len(summaries)]
    for key,label,unit in names:
        factor=100 if key=='charge_success_rate' else 1
        values=[f"{s[key]*factor:.4f} ± {s[key+'_std_across_scenarios']*factor:.4f}" for s in summaries]
        lines.append('| '+label+' | '+unit+' | '+' | '.join(values)+' |')
    lines += ['', '净收益=上述MCS服务订单收益+FCS对EV订单收益−MCS预调度及补电行驶成本。',
              'MCS cost为实际赴约行驶、预调度、前往补电三类移动能耗成本之和，仅保存合计。',
              'MCS cost包含已在净收益中扣除的部分，不重复从净收益扣除；不包含供给EV电量或补电购电。',
              '服务成功和订单收益按匹配记账，MCS cost仅统计截至200步实际发生的移动；未完成行驶不预记成本。',
              '等待统计成功及失败EV的匹配等待，不含赴约、绕行、充电；MCS空闲包含quasi预调度，FCS须所有槽位空闲。',
              '', '逐场景完整数据：latest_scenarios.csv、best_scenarios.csv；指标定义及源码/权重哈希：manifest.json。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--kind',choices=('latest','best','both'),default='both')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--purpose',choices=('formal','smoke'),default='formal')
    p.add_argument('--limit',type=int,default=100)
    args=p.parse_args(argv)
    if not 1<=args.limit<=100:
        p.error('limit must be in1..100')
    seeds=list(FIXED_SEEDS[:args.limit]);validate_scenes(seeds,200,args.purpose)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(1)
    cfg=json.loads((OUTPUT/'config.json').read_text())
    completed=json.loads((OUTPUT/'completed.json').read_text())
    if completed['episode']!=1500:
        raise ValueError('Expected the completed1500-episode self-feature run')
    training_hashes=source_hashes(); eval_hashes=evaluator_hashes()
    if training_hashes!=cfg['source_sha256']:
        raise ValueError('Training sources changed')
    if sha256(cfg['dataset']['path'])!=cfg['dataset']['sha256']:
        raise ValueError('Dataset changed')
    kinds=('latest','best') if args.kind=='both' else (args.kind,)
    checkpoints={}
    with activated():
        for kind in kinds:
            path=OUTPUT/'checkpoints'/f'{kind}_model.pt'
            agent,meta=InferenceAgent.load(path,args.device)
            expected=1500 if kind=='latest' else completed['selection']['selected_episode']
            if meta['episode']!=expected or meta['source_sha256']!=training_hashes:
                raise ValueError('Checkpoint/source mismatch')
            checkpoints[kind]=dict(path=path,sha256=sha256(path),episode=meta['episode'],agent=agent)
        tag=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
        output=(args.output_dir or OUTPUT/f'evaluations/{args.purpose}_business_v2_seeds4100_{seeds[-1]}_{tag}').resolve()
        if not output.is_relative_to(OUTPUT.resolve()):
            p.error('Keep evaluation results under self-feature')
        output.mkdir(parents=True,exist_ok=False)
        references=reference_scenes()
        write_json(output/'manifest.json',dict(
            started_at=now(),purpose=args.purpose,seeds=seeds,max_steps=200,device=args.device,
            greedy=True,checkpoint_selection='training validation only',
            definitions=DEFINITIONS,primary_metrics=list(PRIMARY),profit_parts=list(PROFIT_PARTS),
            mcs_cost_components_saved=False,reward_computation=False,critic_forward=False,
            graph_construction=False,feature_mask=cfg['node_features'],dataset=cfg['dataset'],
            training_source_sha256=training_hashes,evaluator_source_sha256=eval_hashes,
            scene_references=list(references),
            checkpoints={k:{f:str(v[f]) if isinstance(v[f],Path) else v[f]
                         for f in ('path','sha256','episode')} for k,v in checkpoints.items()}))
        initial_hashes={};summaries=[]
        for kind,ctx in checkpoints.items():
            rows=[]
            for index,seed in enumerate(seeds,1):
                engine=InferenceEngine(seed,200);world=engine.world
                scene_hash=initial_world_hash(world)
                if seed in initial_hashes and initial_hashes[seed]!=scene_hash:
                    raise RuntimeError('Checkpoint scenes differ')
                for family,reference in references.items():
                    if reference[seed]!=scene_hash:
                        raise RuntimeError('Scene differs from '+family)
                initial_hashes[seed]=scene_hash
                movement=MovementCost()
                while True:
                    done=engine.execute(engine.prepare(ctx['agent']))
                    movement.observe(world)
                    if done:break
                if engine.step!=200:
                    raise RuntimeError('Expected200 actual simulation steps')
                values=business_metrics(world,movement)
                row=dict(policy='nodeonly_self_feature',checkpoint_kind=kind,
                    checkpoint_episode=ctx['episode'],scenario_seed=seed,steps=engine.step,
                    initial_world_sha256=scene_hash,**values)
                append_csv(output/f'{kind}_scenarios.csv',[row]);rows.append(row)
                print(json.dumps(dict(kind=kind,completed=index,total=len(seeds),seed=seed,
                    success=row['charge_success_rate'],net_profit=row['total_ev_charging_net_profit'],
                    mcs_cost=row['mcs_cost'])),flush=True)
            summary=dict(policy='nodeonly_self_feature',checkpoint_kind=kind,
                         checkpoint_episode=ctx['episode'],scenarios=len(rows))
            for key in METRICS:
                values=[r[key] for r in rows]
                summary[key]=float(np.mean(values))
                summary[key+'_std_across_scenarios']=float(np.std(values,ddof=0))
            append_csv(output/'summary.csv',[summary]);summaries.append(summary)
        if source_hashes()!=training_hashes or evaluator_hashes()!=eval_hashes:
            raise RuntimeError('Sources changed during evaluation')
        if sha256(cfg['dataset']['path'])!=cfg['dataset']['sha256']:
            raise RuntimeError('Dataset changed during evaluation')
        for ctx in checkpoints.values():
            if sha256(ctx['path'])!=ctx['sha256']:
                raise RuntimeError('Checkpoint changed during evaluation')
        write_json(output/'summary.json',summaries);report(output,summaries)
        write_json(output/'completed.json',dict(completed_at=now(),scenarios=len(seeds),
            evaluations=len(seeds)*len(kinds),checkpoint_kinds=list(kinds),
            initial_worlds_paired=True,profit_components_reconciled=True,
            checkpoint_source_dataset_unchanged=True,
            files_sha256={p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file()}))
        print('COMPLETE '+str(output),flush=True)


if __name__=='__main__':
    main()
