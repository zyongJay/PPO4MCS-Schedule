"""XOR-Attention noprior + signed-edge geometry lambda0.01, local_outcome_v1."""
import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import gc
import json
from pathlib import Path
import random
import shutil
import sys
import numpy as np
import torch
import importlib
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
variant = importlib.import_module('experiments.xor-attention.noprior_geometry.runtime')
learning = importlib.import_module('experiments.xor-attention.noprior_geometry.learning')
import eg_bootstrap
from xa_encoder import AGGREGATION_CONFIG
import lo_bootstrap
from experiments.local_outcome_v1 import train as common
from lo_reward import RewardConfig
Agent = variant.Agent
Buffer, collect, update = learning.Buffer, learning.collect, learning.update
OBJECTIVE, CONTRACT, validate = learning.OBJECTIVE, learning.CONTRACT, learning.validate


@dataclass
class Config(common.Config):
    model: str = 'xor_attention'
    episodes: int = 1500
    auxiliary_objective: str = OBJECTIVE
    success_coef: float = 0.
    edge_coef: float = .01
    edge_positive_radius: float = variant.REFERENCE_CONFIG['edge_positive_radius']
    edge_negative_radius: float = variant.REFERENCE_CONFIG['edge_negative_radius']
    edge_radius_mode: str = 'fixed'
    raw_feature_mask: str = variant.FEATURE_MASK
    geometry_reference_sha256: str = variant.REFERENCE_SHA256
    edge_radius_gap: float = .2
    edge_calibration_graphs: int = 16
    edge_calibration_sha256: str = ''
    edge_graphs_per_update: int = 64
    edge_pairs_per_relation: int = 32
    edge_gradient_probe_every: int = 10


sha256, append_csv, append_jsonl = common.sha256, common.append_csv, common.append_jsonl
save, plot = common.save, common.plot


def source_hashes():
    files = set()
    for directory in (variant.HERE, variant.BASE, eg_bootstrap.HERE, eg_bootstrap.PPO, eg_bootstrap.MEAN,
                      eg_bootstrap.SHARED, eg_bootstrap.DEMO):
        files.update(directory.glob('*.py'))
    files.add(variant.masked.HERE / 'runtime.py')
    return {str(p.relative_to(eg_bootstrap.ROOT)): sha256(p) for p in sorted(files)}


def validate_config(cfg):
    validate(cfg)
    if cfg.raw_feature_mask != variant.FEATURE_MASK or cfg.edge_radius_mode != 'fixed':
        raise ValueError('Require zero counts and fixed reference radii')
    if cfg.geometry_reference_sha256 != sha256(variant.REFERENCE):
        raise ValueError('Geometry reference config changed')
    if (set(range(cfg.seed, cfg.seed + cfg.episodes)) |
        set(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count))) & set(range(4100, 4200)):
        raise ValueError('Keep fixed test seeds4100..4199 out of training/validation')
    for key in ('episodes', 'max_steps', 'episodes_per_update', 'epochs', 'minibatch',
                'microbatch', 'eval_every', 'eval_count', 'checkpoint_every', 'torch_threads'):
        if not isinstance(getattr(cfg, key), int) or getattr(cfg, key) <= 0:
            raise ValueError('Nonpositive integer ' + key)
    if cfg.max_steps > 200 or cfg.microbatch > cfg.minibatch:
        raise ValueError('Invalid horizon/microbatch')
    if not 0 < cfg.gamma <= 1 or not 0 <= cfg.gae_lambda <= 1:
        raise ValueError('Invalid discount configuration')
    if set(range(cfg.seed, cfg.seed + cfg.episodes)) & set(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)):
        raise ValueError('Training/validation seed overlap')
    for key in ('actor_lr', 'critic_lr', 'max_grad_norm', 'clip'):
        if not np.isfinite(getattr(cfg, key)) or getattr(cfg, key) <= 0:
            raise ValueError('Invalid optimizer parameter ' + key)
    if not np.isfinite(cfg.entropy_coef) or cfg.entropy_coef < 0:
        raise ValueError('Invalid entropy coefficient')


def evaluate(agent, cfg, episode, output):
    rows = [collect(agent, cfg, episode, greedy=True, seed=seed)[0]
            for seed in range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)]
    append_csv(output / 'validation_scenarios.csv', rows)
    fields = ('local_return_per_mcs', 'charge_success_rate', 'total_ev_charging_net_profit',
              'avg_ev_charging_delay_min', 'mcs_success_events', 'fcs_success_events', 'indirect_fcs_credit_events')
    result = {k: float(np.mean([r[k] for r in rows])) for k in fields}
    result.update(episode=episode, scenario_count=len(rows))
    append_csv(output / 'validation.csv', [result])
    print('VALIDATION ' + json.dumps(result), flush=True)
    return result


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=variant.OUTPUT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--resume', type=Path)
    for key, value in asdict(Config()).items():
        if key not in ('reward', 'edge_calibration_sha256'):
            parser.add_argument('--' + key.replace('_', '-'), type=type(value), default=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    explicit = {k: v for k, v in vars(args).items() if k not in ('output_dir', 'device', 'resume')}
    output = args.output_dir.resolve()
    for protected in (variant.BASE / 'results/formal', variant.BASE / 'results/noprior_utility'):
        if output == protected.resolve() or output.is_relative_to(protected.resolve()):
            raise ValueError('Keep existing XOR-Attention experiments unchanged')
    resume = args.resume.resolve() if args.resume else None
    if resume and resume.parent != output / 'checkpoints':
        raise ValueError('Resume must use this output directory/checkpoints')
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError('Refuse to overwrite an existing experiment')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if resume:
        agent, meta = Agent.load(resume, args.device, optimizers=True)
        data = dict(meta['config']); data.update(explicit)
        data['reward'] = RewardConfig(**data['reward'])
        cfg = Config(**data)
    else:
        cfg = replace(Config(), **explicit)
    validate_config(cfg)
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
    lo_bootstrap.simulator_cwd()
    hashes = source_hashes()
    if resume:
        if meta['source_sha256'] != hashes:
            raise ValueError('Training source changed')
        if any(meta['config'][k] != v for k, v in asdict(cfg).items() if k != 'episodes'):
            raise ValueError('Resume config changed')
        if sha256(output / 'edge_calibration.json') != cfg.edge_calibration_sha256:
            raise ValueError('Radius calibration changed')
        first, index, selection = meta['episode'] + 1, meta['update_index'], meta['selection']
        if cfg.episodes < first - 1:
            raise ValueError('Target episode precedes checkpoint')
        torch.set_rng_state(meta['torch_rng']); np.random.set_state(meta['numpy_rng']); random.setstate(meta['python_rng'])
    else:
        agent = Agent(cfg.model, args.device, cfg.actor_lr, cfg.critic_lr)
        first, index, selection = 1, 0, {}
        radius_report = dict(kind='fixed radii inherited from XORSGCN noprior; no recalibration',
            reference=str(variant.REFERENCE), reference_sha256=cfg.geometry_reference_sha256,
            edge_positive_radius=cfg.edge_positive_radius, edge_negative_radius=cfg.edge_negative_radius,
            parameters_updated=False)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / 'checkpoints'; checkpoints.mkdir(exist_ok=True)
    if not resume:
        radius_report.update(source_sha256=hashes, seed=cfg.seed)
        (output / 'edge_calibration.json').write_text(json.dumps(radius_report, indent=2))
        cfg = replace(cfg, edge_calibration_sha256=sha256(output / 'edge_calibration.json'))
        for relative in hashes:
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(eg_bootstrap.ROOT / relative, target)
    from config import TRACK_DATA_PATH
    dataset = Path(TRACK_DATA_PATH).resolve()
    config = dict(**asdict(cfg), device=args.device, experiment_version=Agent.VERSION, source_sha256=hashes,
        graph_input=32, graph_output=64, graph_task=32, auxiliary_contract=CONTRACT,
        aggregation=AGGREGATION_CONFIG, raw_features=variant.SCHEMA,
        actor_loss_contract='PPO_clip - entropy_coef * entropy + edge_coef * graph_balanced_signed_edge_hinge',
        critic_loss_contract='0.5 * mean((V - same_Serve_GAE_return_target)^2)',
        actor_parameters=sum(p.numel() for p in agent.actor.parameters()),
        critic_parameters=sum(p.numel() for p in agent.critic.parameters()),
        dataset=dict(path=str(dataset), sha256=sha256(dataset)),
        reward_implementation='experiments/local_outcome_v1/lo_reward.py',
        teacher_enabled=False, graph_diagnostics=False, allow_tf32=False,
        runtime=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                     gpu=torch.cuda.get_device_name(agent.device) if agent.device.type == 'cuda' else None))
    if resume:
        saved = json.loads((output / 'config.json').read_text())
        if saved['dataset'] != config['dataset']:
            raise ValueError('Dataset changed')
        import pandas as pd
        history = pd.read_csv(output / 'training_log.csv').to_dict('records')
        if len(history) != first - 1 or [int(r['episode']) for r in history] != list(range(1, first)):
            raise ValueError('Training CSV/checkpoint mismatch')
    else:
        history = []
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    if (output / 'completed.json').exists() and cfg.episodes >= first:
        (output / 'completed.json').unlink()
    print('START ' + json.dumps(dict(first_episode=first, target=cfg.episodes, device=args.device,
          positive_radius=cfg.edge_positive_radius, negative_radius=cfg.edge_negative_radius)), flush=True)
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
        credits_pending.extend(dict(episode=episode, **e) for e in credits)
        business_pending.extend(dict(episode=episode, **e) for e in business)
        if len(pending) < cfg.episodes_per_update and episode < cfg.episodes:
            continue
        index += 1
        metrics = update(agent, buffer, cfg, index); metrics.update(update_index=index)
        for record in pending:
            record.update(metrics)
        append_csv(output / 'training_log.csv', pending); history.extend(pending)
        append_jsonl(output / 'credit_events.jsonl', credits_pending)
        append_jsonl(output / 'business_events.jsonl', business_pending)
        summary = {k: float(np.mean([r[k] for r in pending])) for k in row}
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
        print('UPDATE ' + json.dumps(dict(episode=episode, reward=summary['local_return_per_mcs'],
              success=summary['charge_success_rate'], edge_loss=metrics['auxiliary_loss'],
              replay_error=metrics['preupdate_logprob_max_abs_error'],
              gpu_reserved_mib=metrics['cuda_peak_reserved_mib'])), flush=True)
        buffer, pending, credits_pending, business_pending = Buffer(), [], [], []
        gc.collect()
    (output / 'completed.json').write_text(json.dumps(dict(episode=cfg.episodes, updates=index,
          selection=selection, completed_at=datetime.now().astimezone().isoformat()), indent=2))
    print('COMPLETE ' + str(output), flush=True)


def main(argv=None):
    with variant.activated():
        return _main(argv)


if __name__ == '__main__':
    main()
