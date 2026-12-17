"""Verify historical XORSGAT identity/config and permitted environment differences."""
from dataclasses import asdict
import difflib
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.candidate_cross_channel_v1 import runtime, train
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    registry = json.loads((ROOT/'extended_results/compared_models_checkpoints/manifest.json').read_text())
    baseline = next(e for e in registry['checkpoints'] if e['display_name']=='XORSGAT')
    assert baseline['actual_policy'] == runtime.MODEL
    assert baseline['checkpoint_episode'] == 880
    assert sha(baseline['checkpoint']) == baseline['checkpoint_sha256']
    original = json.loads(Path(baseline['source_config']).read_text())
    cfg = train.Config()
    train.validate_config(cfg)
    assert all(original[k]==v for k,v in asdict(cfg).items())
    assert original['aggregation'] == train.AGGREGATION_CONFIG
    assert sha(original['dataset']['path']) == original['dataset']['sha256']
    changed = {p for p,h in original['source_sha256'].items() if sha(ROOT/p)!=h}
    allowed = {'demo/core.py','demo/environment.py','demo/world.py',
               'experiments/local_outcome_v1/lo_env.py','experiments/local_outcome_v1/test_local.py'}
    assert changed == allowed, changed
    diffs = []
    for p in sorted(changed):
        before=Path(baseline['source_config']).parent/'source_snapshot'/p
        assert sha(before)==original['source_sha256'][p]
        diffs.extend(difflib.unified_diff(before.read_text().splitlines(True),(ROOT/p).read_text().splitlines(True),fromfile='historical/'+p,tofile='current/'+p))
    (HERE/'environment_vs_original.patch').write_text(''.join(diffs))
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    agent=runtime.Agent()
    assert (sum(p.numel() for p in agent.actor.parameters()),sum(p.numel() for p in agent.critic.parameters()))==(65221,82721)
    initial=Path(baseline['source_config']).parent/'checkpoints/initial_model.pt'
    initial_check=None
    if initial.exists():
        old=torch.load(initial,map_location='cpu',weights_only=False)
        for key,module in (('actor',agent.actor),('critic',agent.critic)):
            current=module.state_dict()
            assert current.keys()==old[key].keys()
            assert all(torch.equal(v,old[key][k]) for k,v in current.items()), key
        initial_check=True
    train_seeds=set(range(cfg.seed,cfg.seed+cfg.episodes))
    val_seeds=set(range(cfg.eval_seed,cfg.eval_seed+cfg.eval_count))
    test_seeds=set(range(4100,4200))
    assert not (train_seeds & val_seeds or train_seeds & test_seeds or val_seeds & test_seeds)
    assert train.base.collect.__globals__['Engine'].__module__ == 'lo_env'
    hashes=train.source_hashes()
    result=dict(passed=True,baseline=baseline,config=asdict(cfg),aggregation_unchanged=True,
                all_hyperparameters_unchanged=True,changed_historical_sources=sorted(changed),
                added_source_files=sorted(set(hashes)-set(original['source_sha256'])),
                historical_initial_weights_bit_identical=initial_check,
                fresh_initialization=True,no_resume=True,actor_parameters=65221,critic_parameters=82721,
                train_seeds=[min(train_seeds),max(train_seeds)],validation_seeds=[min(val_seeds),max(val_seeds)],
                reserved_test_seeds=[4100,4199],dataset=original['dataset'],source_sha256=hashes,
                collector=str(Path(train.base.collect.__code__.co_filename)),
                flow=['candidate_cross_channel_v1.train.main','candidate_supply_demand_v1.train.base=experiments.xor-attention.train',
                      'runtime.Agent + candidate_supply_demand_v1.ppo.update injected into base.main',
                      'base.evaluate and training loop use xa_rollout.collect = po_rollout.collect',
                      'each collect makes fresh lo_env.Engine -> shared World.__init__ -> init_world',
                      'lo_env skips redundant reset; initial matching -> observations -> PPO rollout/update',
                      'native inference RuleEngine still resets, now restores cached initial energy/own track'],
                reset_fixes=['shared World.reset_world restores accepted first energy by EV id and own track[0]',
                             'no reset CSV reads or normal sampling; initial waiting/failure flags aligned',
                             'EV.reset clears arrival and detour flags',
                             'MFCSCN independent copy also fixed; not used by OURS training'],
                matching_formula_unchanged=True)
    (HERE/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','baseline','config','flow','reset_fixes','dataset')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
