"""Read-only result audit. Review and formal runs have the same contracts."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import torch
import lo_bootstrap
from lo_model import Agent
from train import source_hashes, sha256
from lo_auxiliary import LEGACY_OBJECTIVE, UTILITY_OBJECTIVE


def audit(directory, episodes):
    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text())
    marker = json.loads((directory / 'completed.json').read_text())
    assert marker['episode'] == episodes == config['episodes']
    assert config['device'] == 'cuda' and config['runtime']['gpu']
    assert config['source_sha256'] == source_hashes(), 'Live sources changed'
    assert config['dataset']['sha256'] == sha256(config['dataset']['path'])
    for relative, digest in config['source_sha256'].items():
        assert sha256(directory / 'source_snapshot' / relative) == digest
    assert config['graph_output'] == 64 and config['graph_input'] == config['graph_task'] == 32
    assert config['global_reward'] is False and config['critic_heads'] == 1
    assert config['auxiliary_schedule'] == 'constant' and config['success_coef'] == .1
    auxiliary = config.get('auxiliary_objective', LEGACY_OBJECTIVE)
    assert auxiliary in (LEGACY_OBJECTIVE, UTILITY_OBJECTIVE)
    if auxiliary == UTILITY_OBJECTIVE:
        assert config['auxiliary_contract']['version'] == UTILITY_OBJECTIVE
        assert config['utility_scale'] > 0 and config['utility_huber_delta'] > 0
    with (directory / 'training_log.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r['episode']) for r in rows] == list(range(1, episodes + 1))
    assert [int(r['scenario_seed']) for r in rows] == list(range(config['seed'], config['seed'] + episodes))
    with (directory / 'updates.csv').open() as f:
        updates = list(csv.DictReader(f))
    assert len(updates) == marker['updates'] == math.ceil(episodes / config['episodes_per_update'])
    for row in rows:
        success, failure = float(row['success_count']), float(row['failure_count'])
        assert abs(float(row['charge_success_rate']) - success / (success + failure)) < 1e-12
        for key in ('reward_reconcile_error', 'margin_reconcile_error'):
            assert abs(float(row[key])) < 1e-7
        assert abs(float(row['actual_operating_cost']) - float(row['routed_operating_cost']) - float(row['unassigned_operating_cost'])) < 1e-7
        assert abs(float(row['total_ev_charging_net_profit']) - float(row['total_ev_charging_profit']) + float(row['mcs_nonservice_movement_cost'])) < 1e-7
        assert float(row['preupdate_logprob_max_abs_error']) < 2e-5
        assert float(row['cuda_peak_allocated_mib']) > 0
        coefficient = 'utility_coefficient' if auxiliary == UTILITY_OBJECTIVE else 'success_coefficient'
        assert float(row[coefficient]) == config['success_coef']
        if auxiliary == UTILITY_OBJECTIVE:
            assert math.isfinite(float(row['utility_huber_loss']))
            assert 'success_brier_after' not in row
    totals = defaultdict(lambda: defaultdict(float))
    with (directory / 'credit_events.jsonl').open() as f:
        for line in f:
            event = json.loads(line); total = totals[event['episode']]
            assert math.isfinite(event['reward'])
            for key in ('reward', 'service_credit', 'failure_credit', 'operating_cost', 'order_margin_delta'):
                total[key] += event[key]
    actual = defaultdict(lambda: defaultdict(float))
    with (directory / 'business_events.jsonl').open() as f:
        for line in f:
            event = json.loads(line); total = actual[event['episode']]
            total[event['kind']] += 1
            if event['kind'] == 'success':
                total[event['provider_type']] += 1
                total['margin'] += event['order_margin']
    for row in rows:
        index = int(row['episode']); total, business = totals[index], actual[index]
        for saved, key in (('episode_local_reward', 'reward'), ('service_credit', 'service_credit'),
            ('failure_credit', 'failure_credit'), ('routed_operating_cost', 'operating_cost'),
            ('hypothetical_order_margin_delta', 'order_margin_delta')):
            assert abs(float(row[saved]) - total[key]) < 1e-7, (index, saved)
        assert business['success'] == float(row['success_count']) - float(row['initial_success_count'])
        assert business['failure'] == float(row['failure_count']) - float(row['initial_failure_count'])
        assert business['MCS'] == float(row['mcs_success_events'])
        assert business['FCS'] == float(row['fcs_success_events'])
        assert abs(business['margin'] - float(row['actual_new_order_margin'])) < 1e-7
    initial = torch.load(directory / 'checkpoints/initial_model.pt', map_location='cpu', weights_only=False)
    latest = torch.load(directory / 'checkpoints/latest_model.pt', map_location='cpu', weights_only=False)
    best = torch.load(directory / 'checkpoints/best_model.pt', map_location='cpu', weights_only=False)
    assert latest['metadata']['episode'] == episodes
    assert best['metadata']['episode'] == marker['selection']['selected_episode']
    for name in ('actor', 'critic'):
        assert latest[name + '_optimizer']['state']
        for value in latest[name].values():
            assert torch.isfinite(value).all()
        assert any(not torch.equal(initial[name][k], latest[name][k])
            for k in latest[name] if k.startswith('graph_encoder.')), name + ' encoder did not update'
    agent, _ = Agent.load(directory / 'checkpoints/latest_model.pt')
    assert not any(isinstance(m, torch.nn.Dropout) for m in agent.actor.modules())
    assert not agent.actor.graph_encoder.record_diagnostics and not agent.critic.graph_encoder.record_diagnostics
    assert (directory / 'convergence_curves.png').stat().st_size > 1000
    with (directory / 'validation_scenarios.csv').open() as f:
        validation = list(csv.DictReader(f))
    assert set(int(r['scenario_seed']) for r in validation).isdisjoint(int(r['scenario_seed']) for r in rows)
    result = dict(model=config['model'], episodes=episodes, updates=len(updates), passed=True,
        peak_allocated_mib=max(float(r['cuda_peak_allocated_mib']) for r in rows),
        peak_reserved_mib=max(float(r['cuda_peak_reserved_mib']) for r in rows),
        max_replay_error=max(float(r['preupdate_logprob_max_abs_error']) for r in rows),
        selected_episode=marker['selection']['selected_episode'],
        last_80_success=sum(float(r['charge_success_rate']) for r in rows[-80:]) / len(rows[-80:]),
        first_80_success=sum(float(r['charge_success_rate']) for r in rows[:80]) / len(rows[:80]),
        indirect_fcs_credit_events=sum(float(r['indirect_fcs_credit_events']) for r in rows))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path); parser.add_argument('--episodes', type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.episodes), indent=2))
