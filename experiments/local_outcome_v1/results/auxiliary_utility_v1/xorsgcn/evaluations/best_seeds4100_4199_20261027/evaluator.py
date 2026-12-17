"""Actor-only fixed100 business evaluation of the XORSGCN Utility best checkpoint."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path('/srv/AI_projects/zyongjay/PPO_v10')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()

def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def verify_sources(hashes):
 bad=[p for p,h in hashes.items() if sha(ROOT/p)!=h]
 if bad:raise RuntimeError('Source changed: '+str(bad))

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--model',choices=['noprior','utility'],required=True)
 parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 args=parser.parse_args()
 if args.model=='noprior':
  from experiments.xorsgcn_edge_geometry_v1.noprior import runtime
  context=runtime.activated()
  run=ROOT/'experiments/xorsgcn_edge_geometry_v1/results/noprior'
  name='XORSGCN-noprior-geometry-lambda0.01'
  expected_episode=1500;expected_version=runtime.VERSION
 else:
  from experiments.baselines.common import bootstrap
  context=nullcontext()
  run=ROOT/'experiments/local_outcome_v1/results/auxiliary_utility_v1/xorsgcn'
  name='XORSGCN-Utility'
  expected_episode=1360;expected_version='local_outcome_v1'
 with context:
  from lo_model import Actor
  from lo_env import Engine as ReferenceEngine
  from lo_reward import RewardConfig
  from node_features_v15 import OptimizedObservationBuilder,OPTIMIZED_SCHEMA,OPTIMIZED_LAYOUT
  from experiments.baselines.nodeonly.inference import InferenceAgent,InferenceEngine as BaseEngine
  from experiments.baselines.common.environment import initial_world_hash
  from experiments.baselines.common.evaluation import append_csv
  from experiments.baselines.common.test_baselines import physical_state
  from experiments.baselines.nodeonly.self_feature.evaluation.metrics import (
   MovementCost,business_metrics,METRICS,PRIMARY,PROFIT_PARTS,DEFINITIONS)
  cfg=json.loads((run/'config.json').read_text());completed=json.loads((run/'completed.json').read_text())
  seeds=list(range(4100,4200))
  assert completed['episode']==cfg['episodes']==3500
  assert completed['selection']['selected_episode']==expected_episode
  assert cfg['max_steps']==200
  assert not set(seeds)&(set(range(cfg['seed'],cfg['seed']+cfg['episodes']))|set(range(cfg['eval_seed'],cfg['eval_seed']+cfg['eval_count'])))
  assert cfg['reward']==vars(RewardConfig())
  verify_sources(cfg['source_sha256'])
  assert sha(cfg['dataset']['path'])==cfg['dataset']['sha256']
  checkpoint=run/'checkpoints/best_model.pt';checkpoint_hash=sha(checkpoint)
  payload=torch.load(checkpoint,map_location='cpu',weights_only=False);meta=payload['metadata']
  assert payload['version']==expected_version and payload['model']=='xorsgcn'
  assert payload['raw_features']==OPTIMIZED_SCHEMA
  assert meta['episode']==expected_episode and meta['source_sha256']==cfg['source_sha256']
  assert meta['config']['reward']==cfg['reward']
  if args.model=='noprior':assert cfg['edge_coef']==.01 and 'raw_feature_mask' in cfg
  else:assert cfg['auxiliary_objective']=='action_utility_v1' and cfg['success_coef']==.1
  torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
  actor=Actor('xorsgcn').to(args.device)
  actor.load_state_dict(payload['actor'],strict=True);actor.requires_grad_(False);actor.eval();del payload
  class Policy(InferenceAgent):
   def choose(self,observations,remaining_time):
    self.last_observations=observations
    for obs in observations:
     states=obs['low_self_state'];cursor=1
     counts=[]
     for count,width in ((10,18),(5,10),(300,13)):
      end=cursor+count*width;counts.append(states[cursor:end].reshape(count,width)[:,-4:]);cursor=end
     if args.model=='noprior':assert all(not np.any(x) for x in counts)
     else:self.counts_nonzero_seen=getattr(self,'counts_nonzero_seen',False) or any(np.any(x) for x in counts)
    return super().choose(observations,remaining_time)
  policy=Policy(actor,args.device)
  class Engine(BaseEngine):
   def __init__(self,seed):
    super().__init__(seed,200);self.world.obs_builder=OptimizedObservationBuilder(self.world)
  class ReferencePolicy:
   def decide(self,observations,global_state,context,uniforms,*,greedy=False):
    self.last_observations=observations
    if not observations:return [],[],[]
    def tensor(v,dtype=torch.float32):return torch.as_tensor(np.asarray(v),device=args.device,dtype=dtype)
    with torch.no_grad():
     logits,_=actor(tensor([o['low_self_state'] for o in observations]),tensor([o['low_candidates'] for o in observations]),tensor(np.broadcast_to(context,(len(observations),5)).copy()))
     masks=tensor([o['low_candidate_mask'] for o in observations],torch.bool)
     actions=logits.masked_fill(~masks,torch.finfo(logits.dtype).min).argmax(-1).cpu().tolist()
    return actions,[0.]*len(actions),[0.]*len(actions)
  # Full first-scene parity against the training engine: inputs, actions and physics.
  mine=Engine(4100);ref=ReferenceEngine(4100,200,RewardConfig());ref_policy=ReferencePolicy();decision_count=0
  for _ in range(200):
   a=mine.prepare(policy);b=ref.prepare(ref_policy,greedy=True)
   assert len(policy.last_observations)==len(ref_policy.last_observations)
   for x,y in zip(policy.last_observations,ref_policy.last_observations):
    for key in ['low_self_state','low_candidates','low_candidate_mask','candidate_ids']:
     np.testing.assert_array_equal(x[key],y[key])
    decision_count+=1
   assert [(x.get('requested_mode'),x.get('target_pos'),x.get('low_candidate_id'),x.get('high_option_id')) for x in a.actions]==[(x.get('requested_mode'),x.get('target_pos'),x.get('low_candidate_id'),x.get('high_option_id')) for x in b.actions]
   done=mine.execute(a);assert done==ref.execute(b)
   assert physical_state(mine)==physical_state(ref)
   if done:break
  assert mine.step==200
  print('PARITY '+json.dumps(dict(model=name,steps=200,decisions=decision_count,inputs_actions_physics_equal=True)),flush=True)
  del mine,ref
  references={}
  for family in ['static','random']:
   path=ROOT/f'experiments/baselines/{family}/results/formal_seeds4100_4199_20261022/scenarios.csv'
   with path.open() as f:reference=list(csv.DictReader(f))
   assert [int(r['scenario_seed']) for r in reference]==seeds
   references[family]={int(r['scenario_seed']):r['initial_world_sha256'] for r in reference}
  output=run/'evaluations/best_seeds4100_4199_20261027'
  output.mkdir(parents=True,exist_ok=False)
  shutil.copy2(__file__,output/'evaluator.py')
  eval_sources={}
  for module in list(sys.modules.values()):
   path=getattr(module,'__file__',None)
   if path and str(path).endswith('.py'):
    p=Path(path).resolve()
    if p.is_file() and p.is_relative_to(ROOT):eval_sources[str(p.relative_to(ROOT))]=sha(p)
  write(output/'manifest.json',dict(started_at=now(),policy=name,checkpoint=str(checkpoint),checkpoint_kind='best',checkpoint_episode=meta['episode'],checkpoint_sha256=checkpoint_hash,seeds=seeds,max_steps=200,device=args.device,greedy=True,critic_forward=False,reward_computation=False,parameter_updates=False,auxiliary_loss_computation=False,definitions=DEFINITIONS,primary_metrics=list(PRIMARY),profit_parts=list(PROFIT_PARTS),dataset=cfg['dataset'],training_source_sha256=cfg['source_sha256'],evaluation_source_sha256=eval_sources,evaluator_sha256=sha(__file__),raw_feature_mask=cfg.get('raw_feature_mask','none: all four neighborhood counts retained'),training_reward=cfg['reward'],training_auxiliary=cfg['auxiliary_objective'],training_auxiliary_coefficient=cfg.get('edge_coef',cfg['success_coef']),parity=dict(seed=4100,steps=200,decisions=decision_count,inputs_actions_physics_equal=True)))
  rows=[]
  for i,seed in enumerate(seeds,1):
   engine=Engine(seed);identity=initial_world_hash(engine.world)
   assert all(r[seed]==identity for r in references.values())
   movement=MovementCost()
   while True:
    done=engine.execute(engine.prepare(policy));movement.observe(engine.world)
    if done:break
   assert engine.step==200
   row=dict(policy=name,checkpoint_kind='best',checkpoint_episode=expected_episode,scenario_seed=seed,steps=engine.step,initial_world_sha256=identity,**business_metrics(engine.world,movement))
   append_csv(output/'scenarios.csv',[row]);rows.append(row)
   print(f'SCENE {name} {i}/100 seed={seed} success={row["charge_success_rate"]:.6f}',flush=True)
  if args.model=='utility':assert policy.counts_nonzero_seen
  summary=dict(policy=name,checkpoint_kind='best',checkpoint_episode=expected_episode,scenarios=100)
  for key in METRICS:
   values=[r[key] for r in rows];summary[key]=float(np.mean(values));summary[key+'_std_across_scenarios']=float(np.std(values,ddof=0))
  verify_sources(cfg['source_sha256']);verify_sources(eval_sources)
  assert sha(cfg['dataset']['path'])==cfg['dataset']['sha256'] and sha(checkpoint)==checkpoint_hash
  write(output/'summary.json',summary);append_csv(output/'summary.csv',[summary])
  labels=[('charge_success_rate','EV充电成功率','%',100),('total_ev_charging_net_profit','MCS+FCS总净收益','元/场景',1),('avg_ev_charging_delay_min','EV平均匹配前等待','分钟/EV',1),('avg_mcs_idle_time_min','MCS平均累计空闲','分钟/辆',1),('avg_fcs_idle_time_min','FCS平均累计完全空闲','分钟/站',1),('mcs_cost','MCS实际移动总成本','元/场景',1),('mcs_ev_charging_profit','MCS服务订单收益','元/场景',1),('fcs_ev_charging_profit','FCS对EV订单收益','元/场景',1),('mcs_nonservice_movement_cost','MCS预调度及补电行驶成本','元/场景',1)]
  lines=[f'# {name} Best 固定100场景测试','',f'Best 第 {expected_episode} episode；固定种子4100–4199，每场景200步。','Actor-only argmax推理，无Critic、reward、辅助损失或参数更新。','首场景与原训练引擎完整200步的观测、动作、物理状态一致；全部场景与Static/Random初始状态配对。','逐场景等权平均；标准差ddof=0。','','| 指标 | 单位 | 均值 ± 标准差 |','|---|---|---:|']
  for key,label,unit,factor in labels:lines.append(f'| {label} | {unit} | {summary[key]*factor:.4f} ± {summary[key+"_std_across_scenarios"]*factor:.4f} |')
  lines+=['','总净收益=MCS服务订单收益+FCS对EV订单收益−MCS预调度及补电行驶成本。','MCS cost仅记录实际赴约、预调度、前往补电行驶能耗成本之和，不重复从净收益扣除。','成功按匹配统计，等待不含行驶及充电；完整定义、输入设置及溯源见manifest.json。']
  (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
  write(output/'completed.json',dict(completed_at=now(),scenarios=100,initial_worlds_paired=True,training_engine_parity=True,profit_components_reconciled=True,source_data_checkpoint_unchanged=True,files_sha256={p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()}))
  print('COMPLETE '+str(output),flush=True)

if __name__=='__main__':main()
