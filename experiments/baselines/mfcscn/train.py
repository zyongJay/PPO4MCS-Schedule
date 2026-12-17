"""Frozen forecast + primitive nodes, quasi actions, pure MAPPO/local_outcome_v1."""
import argparse
from dataclasses import dataclass, asdict
from datetime import datetime
from zoneinfo import ZoneInfo
import gc
import json
import os
from pathlib import Path
import random
import shutil
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.baselines.mfcscn import bootstrap
import lo_bootstrap
from experiments.local_outcome_v1 import train as common
from experiments.baselines.mfcscn.policy.model import Agent
from experiments.baselines.mfcscn.policy.observation import SCHEMA, SELF_DIM
from experiments.baselines.mfcscn.forecasting.adapter import load_forecaster
from experiments.baselines.mfcscn.runtime_artifacts import capture_logs, restore_logs
from experiments.baselines.mfcscn.plotting import plot
from experiments.baselines.mfcscn.rollout import Buffer, collect
from po_ppo import update, require_ppo_only


@dataclass
class Config(common.Config):
    model: str = 'mfcscn'
    episodes: int = 1500
    success_coef: float = 0.
    auxiliary_objective: str = 'none'


sha256 = common.sha256
append_csv = common.append_csv
append_jsonl = common.append_jsonl

def save(agent, path, cfg, episode, index, selection, hashes):
    metadata = dict(episode=episode, update_index=index, config=asdict(cfg), selection=dict(selection),
        source_sha256=hashes, saved_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate(),
        torch_cuda_rng=torch.cuda.get_rng_state_all() if agent.device.type == 'cuda' else None,
        log_commits=capture_logs(path.parent.parent),
        forecaster_metadata_sha256=agent.forecaster.digest,
        forecaster_model_sha256=agent.forecaster.metadata['model_sha256'])
    temporary = path.with_suffix('.tmp.pt')
    agent.save(temporary, metadata); os.replace(temporary, path)


def source_hashes():
    files = [q for q in bootstrap.HERE.rglob('*.py')
             if not {'results', '.deps', '__pycache__'}.intersection(q.relative_to(bootstrap.HERE).parts)]
    for directory in (bootstrap.NODEONLY, bootstrap.HERE.parent / 'handcrafted', bootstrap.PPO,
                      bootstrap.SHARED, bootstrap.DEMO, bootstrap.HERE.parent / 'common'):
        files.extend(directory.glob('*.py'))
    files += [bootstrap.METRICS, bootstrap.HERE / 'train_all.sh', bootstrap.HERE / 'plot_training.sh',
              bootstrap.HERE / 'requirements.txt', bootstrap.HERE / 'environment/physics/PROVENANCE.json']
    return {str(q.relative_to(bootstrap.ROOT)): sha256(q) for q in sorted(set(files))}


def evaluate(agent, cfg, episode, output):
    rows = [collect(agent, cfg, episode, greedy=True, seed=seed)[0]
            for seed in range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)]
    append_csv(output / 'validation_scenarios.csv', rows)
    fields = ('local_return_per_mcs', 'charge_success_rate', 'total_ev_charging_net_profit',
              'avg_ev_charging_delay_min', 'avg_mcs_idle_time_min', 'avg_fcs_idle_time_min', 'mcs_cost',
              'mcs_success_events', 'fcs_success_events', 'indirect_fcs_credit_events',
              'forecast_mae', 'forecast_rmse', 'persistence_mae', 'persistence_rmse')
    result = {key: float(np.mean([r[key] for r in rows])) for key in fields}
    result.update(episode=episode, scenario_count=len(rows))
    append_csv(output / 'validation.csv', [result])
    print('VALIDATION ' + json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=bootstrap.OUTPUT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--forecaster', type=Path, default=bootstrap.FORECASTER)
    defaults = Config()
    for key, value in asdict(defaults).items():
        if key == 'reward':
            continue
        choices = ('mfcscn',) if key == 'model' else ('none',) if key == 'auxiliary_objective' else None
        parser.add_argument('--' + key.replace('_', '-'), default=value, type=type(value), choices=choices)
    args = parser.parse_args(argv)
    cfg = Config(**{k: getattr(args, k) for k in asdict(defaults) if k != 'reward'})
    require_ppo_only(cfg)
    if any(getattr(cfg, k) <= 0 for k in ('episodes', 'max_steps', 'episodes_per_update', 'epochs',
        'minibatch', 'microbatch', 'eval_every', 'eval_count', 'checkpoint_every', 'torch_threads')):
        raise ValueError('Nonpositive config')
    if cfg.max_steps > 200 or cfg.microbatch > cfg.minibatch:
        raise ValueError('Invalid horizon/microbatch')
    if not 0 < cfg.gamma <= 1 or not 0 <= cfg.gae_lambda <= 1:
        raise ValueError('Invalid discount config')
    if set(range(cfg.seed, cfg.seed + cfg.episodes)).intersection(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)):
        raise ValueError('Train/validation overlap')
    if set(range(cfg.seed, cfg.seed + cfg.episodes)) & set(range(4100, 4200)) or set(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)) & set(range(4100, 4200)):
        raise ValueError('Training/validation must not overlap fixed test seeds4100..4199')
    output = args.output_dir.resolve(); resume = args.resume.resolve() if args.resume else None
    if not output.is_relative_to((bootstrap.HERE / 'results').resolve()):
        raise ValueError('Keep MFCSCN outputs inside mfcscn/results')
    if resume and resume.parent != output / 'checkpoints':
        raise ValueError("Resume must use this run's checkpoints directory")
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError('Refuse to overwrite an existing experiment')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
    lo_bootstrap.simulator_cwd()
    hashes = source_hashes()
    forecaster = load_forecaster(output / 'forecaster' if resume else args.forecaster.resolve())
    if resume:
        agent, meta = Agent.load(resume, args.device, optimizers=True, forecaster=forecaster)
        if (meta['forecaster_metadata_sha256'] != forecaster.digest or
            meta['forecaster_model_sha256'] != forecaster.metadata['model_sha256']):
            raise ValueError('Frozen predictor changed')
        if meta['source_sha256'] != hashes:
            raise ValueError('Source changed; preserve run and start a new revision')
        if any(meta['config'][k] != v for k, v in asdict(cfg).items() if k != 'episodes'):
            raise ValueError('Resume config changed')
        if cfg.episodes < meta['episode']:
            raise ValueError('Resume target is before the saved episode')
        restore_logs(output, meta['log_commits'])
        first, index, selection = meta['episode'] + 1, meta['update_index'], meta['selection']
        torch.set_rng_state(meta['torch_rng']); np.random.set_state(meta['numpy_rng']); random.setstate(meta['python_rng'])
        if args.device == 'cuda' and meta.get('torch_cuda_rng') is not None:
            torch.cuda.set_rng_state_all(meta['torch_cuda_rng'])
    else:
        agent = Agent(cfg.model, args.device, cfg.actor_lr, cfg.critic_lr, forecaster)
        first, index, selection = 1, 0, {}
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / 'checkpoints'; checkpoints.mkdir(exist_ok=True)
    if not resume:
        shutil.copytree(forecaster.directory, output / 'forecaster')
        forecaster = load_forecaster(output / 'forecaster')
        agent.forecaster = forecaster
        for relative in hashes:
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bootstrap.ROOT / relative, target)
    config = dict(**asdict(cfg), device=args.device, experiment_version=Agent.VERSION, source_sha256=hashes,
        experiment_name='MFCSCN-Forecast-MAPPO-LocalOutcome-v1',
        forecast_features=SCHEMA,
        forecaster_metadata_sha256=forecaster.digest,
        forecaster_model_sha256=forecaster.metadata['model_sha256'], forecast_is_frozen=True,
        forecast_history_steps=6, forecast_horizon=2, forecast_progress_denominator=200, policy_state_width=SELF_DIM, node_embedding_dim=32, task_dim=32,
        candidate_count_feature=False, actor_head='same as NodeOnly, XOR distance form',
        critic_head='same NodeOnly candidate encoder, masked pooling and value head',
        graph_aggregation=False, signed_edges=False, edge_coef=0.,
        reference_experiment='xorsgcn_edge_geometry_v1/lambda_0p01',
        test_seeds=list(range(4100,4200)),
        reward_implementation='experiments/local_outcome_v1/lo_reward.py',
        actor_context='remaining_time plus frozen forecast embedded with own attributes', critic_heads=1, global_reward=False, allow_tf32=False,
        auxiliary_schedule='disabled', auxiliary_contract=dict(objective='none', labels_generated=False,
            loss_computed=False, rank_loss=False, legacy_success_output=False),
        actor_loss_contract='PPO_clip - entropy_coef * entropy',
        critic_loss_contract='0.5 * mean((V - same_Serve_GAE_return_target)^2)',
        reward_contract='.75*(service-1.5*failure+.15*(signed_order_margin_delta-operating_cost)/40)+.25*wait+safety',
        profit_contract='unchanged operating KPI, FCS EV only; no internal recharge sales',
        actor_parameters=sum(p.numel() for p in agent.actor.parameters()),
        critic_parameters=sum(p.numel() for p in agent.critic.parameters()),
        runtime=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                     gpu=torch.cuda.get_device_name(agent.device) if agent.device.type == 'cuda' else None))
    from config import TRACK_DATA_PATH
    dataset = Path(TRACK_DATA_PATH).resolve()
    config['dataset'] = dict(path=str(dataset), sha256=sha256(dataset))
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    history = []
    if resume:
        import pandas as pd
        history = pd.read_csv(output / 'training_log.csv').to_dict('records')
        if len(history) != first - 1:
            raise ValueError('Resume CSV/checkpoint mismatch')
    print('START ' + json.dumps(dict(model=cfg.model, device=args.device, first_episode=first,
        target=cfg.episodes, auxiliary_objective='none', frozen_forecaster=forecaster.metadata['model_sha256'])), flush=True)
    if not resume:
        result = evaluate(agent, cfg, 0, output)
        selection = dict(max_success=result['charge_success_rate'], selected_success=result['charge_success_rate'],
            selected_profit=result['total_ev_charging_net_profit'], selected_episode=0)
        save(agent, checkpoints / 'initial_model.pt', cfg, 0, 0, selection, hashes)
        save(agent, checkpoints / 'best_model.pt', cfg, 0, 0, selection, hashes)
    buffer, pending, credits_pending, business_pending = Buffer(), [], [], []
    for episode in range(first, cfg.episodes + 1):
        row, buffer, credits, business = collect(agent, cfg, episode, buffer)
        pending.append(row)
        credits_pending.extend(dict(episode=episode, **event) for event in credits)
        business_pending.extend(dict(episode=episode, **event) for event in business)
        if len(pending) < cfg.episodes_per_update and episode < cfg.episodes:
            continue
        index += 1
        metrics = update(agent, buffer, cfg, index); metrics.update(update_index=index)
        for record in pending:
            record.update(metrics)
        append_csv(output / 'training_log.csv', pending); history.extend(pending)
        append_jsonl(output / 'credit_events.jsonl', credits_pending)
        append_jsonl(output / 'business_events.jsonl', business_pending)
        summary = {key: float(np.mean([r[key] for r in pending])) for key in row}
        summary.update(metrics, episode=episode)
        append_csv(output / 'updates.csv', [summary]); plot(history, output / 'convergence_curves.png')
        if episode % cfg.eval_every == 0 or episode == cfg.episodes:
            result = evaluate(agent, cfg, episode, output)
            maximum = max(selection['max_success'], result['charge_success_rate'])
            if result['charge_success_rate'] >= maximum - .001 and (
                selection['selected_success'] < maximum - .001 or result['total_ev_charging_net_profit'] > selection['selected_profit']):
                selection.update(max_success=maximum, selected_success=result['charge_success_rate'],
                    selected_profit=result['total_ev_charging_net_profit'], selected_episode=episode)
                save(agent, checkpoints / 'best_model.pt', cfg, episode, index, selection, hashes)
            selection['max_success'] = maximum
        save(agent, checkpoints / 'latest_model.pt', cfg, episode, index, selection, hashes)
        if episode % cfg.checkpoint_every == 0 or episode == cfg.episodes:
            save(agent, checkpoints / f'model_episode_{episode}.pt', cfg, episode, index, selection, hashes)
        print('UPDATE ' + json.dumps(dict(episode=episode, update=index, reward=summary['local_return_per_mcs'],
            success=summary['charge_success_rate'], profit=summary['total_ev_charging_net_profit'],
            critic_mse=metrics['critic_postupdate_mse'], forecast_mae=summary['forecast_mae'], replay_error=metrics['preupdate_logprob_max_abs_error'],
            gpu_reserved_mib=metrics['cuda_peak_reserved_mib'])), flush=True)
        buffer, pending, credits_pending, business_pending = Buffer(), [], [], []
        gc.collect()
    (output / 'completed.json').write_text(json.dumps(dict(episode=cfg.episodes, updates=index,
        selection=selection, completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()), indent=2))
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    if os.environ.get('MFCSCN_DETACHED') == '1':
        import signal
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    main()
