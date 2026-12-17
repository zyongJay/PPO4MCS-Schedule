"""Read independent retraining progress and verify its config/provenance."""
from datetime import datetime
import csv
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    audit=json.loads((HERE/'audit.json').read_text())
    output=Path(plan['output'])
    cfg=json.loads((output/'config.json').read_text())
    assert all(cfg[k]==v for k,v in audit['config'].items())
    assert cfg['source_sha256']==audit['source_sha256']
    assert cfg['device']=='cuda'
    assert cfg['actor_parameters']==65221 and cfg['critic_parameters']==82721
    assert cfg['aggregation']['readout']['version']=='candidate_cross_channel_v1'
    snapshot=output/'source_snapshot'
    assert all(hashlib.sha256((snapshot/p).read_bytes()).hexdigest()==h for p,h in audit['source_sha256'].items())
    def rows(name):
        p=output/name
        if not p.exists():return []
        with p.open() as f:return list(csv.DictReader(f))
    history=rows('training_log.csv');updates=rows('updates.csv');val=rows('validation.csv')
    latest=history[-1] if history else None
    if latest:
        for key in ('actor_loss','critic_loss','charge_success_rate','local_return_per_mcs','reward_reconcile_error','margin_reconcile_error','preupdate_logprob_max_abs_error'):
            assert math.isfinite(float(latest[key])), key
        assert abs(float(latest['reward_reconcile_error']))<1e-8
        assert abs(float(latest['margin_reconcile_error']))<1e-7
        assert len(history)==int(latest['episode'])
    result=dict(checked_at=datetime.now(__import__('zoneinfo').ZoneInfo('Asia/Shanghai')).isoformat(),output=str(output),
                config_matches_original_hyperparameters=True,source_snapshot_verified=True,
                device='cuda',episodes_logged=len(history),updates_logged=len(updates),
                latest_training=latest,latest_validation=val[-1] if val else None,
                checkpoints=sorted(p.name for p in (output/'checkpoints').glob('*.pt')),
                completed=(output/'completed.json').exists(),unit=plan['unit']+'.service')
    (HERE/'status.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('latest_training',)},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
