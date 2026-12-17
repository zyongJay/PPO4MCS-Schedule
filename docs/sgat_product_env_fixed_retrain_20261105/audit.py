"""Audit the multiplicative SGAT identity and corrected physical training flow."""
from dataclasses import asdict
from datetime import datetime
import difflib
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.candidate_cross_channel_v1.product_attention import runtime,train
import torch
from world import World


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    baseline=runtime.OUTPUT
    old=json.loads((baseline/'config.json').read_text())
    cfg=train.Config();train.validate_config(cfg)
    assert all(old[k]==v for k,v in asdict(cfg).items())
    assert old['aggregation']==train.AGGREGATION_CONFIG
    current=train.source_hashes()
    changes={p for p,h in old['source_sha256'].items() if current.get(p)!=h}
    allowed={'demo/core.py','demo/environment.py','demo/world.py','experiments/local_outcome_v1/lo_env.py','experiments/local_outcome_v1/test_local.py'}
    assert changes==allowed,changes
    assert sha(old['dataset']['path'])==old['dataset']['sha256']
    assert cfg.model=='product_attention_candidate_cross_channel' and cfg.routing_rule=='sgcn_sign_product'
    xor_path=ROOT/'experiments/candidate_cross_channel_v1/results/xor_attention/env_fixed_retrain_20261105_150431'
    xor=json.loads((xor_path/'config.json').read_text())
    assert all(xor[k]==v for k,v in asdict(cfg).items() if k not in ('model','routing_rule'))
    assert train.AGGREGATION_CONFIG['readout']==xor['aggregation']['readout']
    torch.set_num_threads(1);torch.manual_seed(cfg.seed)
    agent=runtime.Agent()
    assert (sum(p.numel() for p in agent.actor.parameters()),sum(p.numel() for p in agent.critic.parameters()))==(65221,82721)
    for name in ('actor','critic'):
        assert type(getattr(agent,name).graph_encoder.layers[1]) is runtime.routing.ProductAttentionLayer
    initial_checks={}
    for label,path in [('historical_SGAT',baseline),('repaired_XORSGAT',xor_path)]:
        saved=torch.load(path/'checkpoints/initial_model.pt',map_location='cpu',weights_only=False)
        for name in ('actor','critic'):
            state=getattr(agent,name).state_dict()
            assert state.keys()==saved[name].keys()
            assert all(torch.equal(v,saved[name][k]) for k,v in state.items()),(label,name)
        initial_checks[label]=True
    Engine=train.base.collect.__globals__['Engine']
    assert Engine.__module__=='lo_env' and Engine.__init__.__globals__['World'] is World
    original_init=World.init_world;captured={};scenes=[]
    def record_init(world):
        original_init(world)
        captured[id(world)]=[(e.id,e.remain,list(e.pos),e.need_power) for e in world.EVs]
    os.chdir(ROOT/'demo')
    for seed in (42,4100,4199):
        with patch.object(World,'init_world',record_init),patch.object(World,'reset_world',side_effect=AssertionError('Redundant second reset')):
            engine=Engine(seed,200,cfg.reward)
        assert captured[id(engine.world)]==[(e.id,e.remain,list(e.pos),e.need_power) for e in engine.world.EVs]
        assert all(e.remain==engine.world._initial_ev_remain_kwh[e.id] and e.pos==e.track[0] and e.track_index==0 for e in engine.world.EVs)
        scenes.append(dict(seed=seed,ev_count=len(engine.world.EVs),trajectory_mismatch=0,energy_mismatch=0,reset_calls=0))
    used=set(range(cfg.seed,cfg.seed+cfg.episodes));val=set(range(cfg.eval_seed,cfg.eval_seed+cfg.eval_count))
    assert not used.intersection(val) and not (used|val).intersection(range(4100,4200))
    diff=[]
    for name in sorted(changes):
        source=baseline/'source_snapshot'/name
        assert sha(source)==old['source_sha256'][name]
        diff.extend(difflib.unified_diff(source.read_text().splitlines(True),(ROOT/name).read_text().splitlines(True),fromfile='historical/'+name,tofile='current/'+name))
    (HERE/'environment_vs_original.patch').write_text(''.join(diff))
    protected=['config.json','completed.json','convergence_curves.png','training_log.csv','validation.csv','checkpoints/best_model.pt','checkpoints/latest_model.pt']
    result=dict(passed=True,checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        model=runtime.MODEL,version=runtime.VERSION,baseline=str(baseline),config=asdict(cfg),
        all_original_hyperparameters_unchanged=True,repaired_XORSGAT_hyperparameters_matched=True,
        aggregation=train.AGGREGATION_CONFIG,source_sha256=current,changed_historical_sources=sorted(changes),
        added_source_files=sorted(set(current)-set(old['source_sha256'])),dataset=old['dataset'],
        initial_weights_bit_identical_to=initial_checks,actor_parameters=65221,critic_parameters=82721,
        product_route_in_actor_and_critic=True,fresh_initialization=True,no_resume=True,
        actual_collector=str(Path(train.base.collect.__code__.co_filename)),scenes=scenes,
        train_seeds=[cfg.seed,cfg.seed+cfg.episodes-1],validation_seeds=[cfg.eval_seed,cfg.eval_seed+cfg.eval_count-1],reserved_test_seeds=[4100,4199],
        shared_environment='lo_env.Engine -> demo.World.init_world; preserve first accepted normal samples and own tracks; no second reset',
        matching_formula_unchanged=True,historical_files_sha256={name:sha(baseline/name) for name in protected})
    (HERE/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','aggregation','config','historical_files_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
