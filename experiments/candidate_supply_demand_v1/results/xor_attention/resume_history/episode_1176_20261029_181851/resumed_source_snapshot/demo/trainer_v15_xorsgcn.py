"""Shared Low-only engine for XORSGCN and the independent fresh GCN control."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF',
                      'expandable_segments:True,garbage_collection_threshold:0.8')

import numpy as np
import pandas as pd
import torch

from agent_v15_xorsgcn import V15XorSGCNAgent
from collect_v15_xorsgcn import FixedHighSummary, collect_episode
from config import (MAX_STEPS_PER_EPISODE, MAX_SERVE_OPTION_STEPS,
                    MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS, MCS_RECHARGE_THRESHOLD,
                    MCS_CRITIC_STATE_DIM, MCS_HIGH_FEAT_DIM, TOP_K_MCS_CANDIDATES)
from global_xor_sgcn_v15 import (AGGREGATION_CONFIG, LEGACY_GRAPH_HIDDEN_DIM,
                                resolve_graph_hidden_dim)
from loss_v15_xorsgcn import XorLossConfig
from memory_efficient_ppo_v16 import memory_efficient_ppo_update
from node_features_v15 import feature_spec, checkpoint_feature_version
from plot_v15_xorsgcn import (CURVE_PANELS, TRAINING_LOG_SCHEMA_VERSION,
                             plot_curves, training_update_metrics)
import reward as reward_constants
from rollout_v15_xorsgcn import XorSGCNRolloutBuffer
from train import (CHECKPOINT_SELECTION_WINDOW, CHECKPOINT_SUCCESS_TOLERANCE,
                   PPO_DROPOUT_POLICY, disable_ppo_dropout)
from train_v15 import release_unused_cuda_cache
from training_artifacts_v15 import resolve_training_artifacts, ensure_fresh_artifacts


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / 'training_results_v15_xorsgcn'
TRAINING_ENGINE_VERSION = 'dedicated_low_only_v4_versioned_node_features'


@dataclass(frozen=True)
class TrainingModelSpec:
    experiment_version: str
    agent_class: type
    default_output_dir: Path
    aggregation_stage: str
    aggregation_config: dict
    configurable_graph_width: bool = False
    configurable_gcn_profile: bool = False


XOR_MODEL_SPEC = TrainingModelSpec('v15-xorsgcn', V15XorSGCNAgent, DEFAULT_OUTPUT_DIR,
    'full_persistent_dual_channel_xor_sgcn', AGGREGATION_CONFIG, configurable_graph_width=True)


def parse_args(argv=None, *, model_spec=XOR_MODEL_SPEC):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (('episodes', 300), ('episodes-per-update', 8),
                          ('max-steps', MAX_STEPS_PER_EPISODE), ('seed', 42),
                          ('hidden-dim', 128), ('update-epochs', 5),
                          ('low-minibatch-size', 512), ('low-microbatch-size', 128),
                          ('diagnostic-chunk-size', 64), ('plot-window', 20),
                          ('checkpoint-every', 40), ('torch-threads', 1),
                          ('max-serve-option-steps', MAX_SERVE_OPTION_STEPS),
                          ('max-no-candidate-low-replans', MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS)):
        parser.add_argument('--' + name, type=int, default=default)
    for name, default in (('low-actor-lr', 3e-4), ('low-critic-lr', 5e-4),
                          ('low-gamma', .99), ('low-gae-lambda', .95),
                          ('clip-ratio', .2), ('low-entropy-coef', .01), ('max-grad-norm', .5),
                          ('fixed-high-recharge-threshold-kwh', MCS_RECHARGE_THRESHOLD)):
        parser.add_argument('--' + name, type=float, default=default)
    for field, default in asdict(XorLossConfig()).items():
        parser.add_argument('--' + field.replace('_', '-'), type=float, default=default)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--checkpoint-dir', type=Path,
                        help='Checkpoint folder; defaults to the report output directory')
    parser.add_argument('--artifact-suffix', default='',
                        help='Report filename suffix, e.g. _32dim; checkpoint filenames stay unchanged')
    parser.add_argument('--resume', type=Path)
    if model_spec.configurable_graph_width:
        parser.add_argument('--graph-hidden-dim', type=int, default=None,
                            help='Per B/U channel: auto 32 for optimized, 10 for legacy; resume saved width')
    if model_spec.configurable_gcn_profile:
        parser.add_argument('--gcn-dimension-profile', choices=('legacy', 'width32'), default=None,
                            help='auto: width32 for optimized, legacy otherwise; resume saved profile')
    parser.add_argument('--node-features', choices=('auto', 'legacy', 'optimized'), default='auto',
                        help='auto: optimized for fresh training; checkpoint schema for resume')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--preupdate-diagnostics', action='store_true',
                        help='Extra Actor/Critic pass for PPO replay/value diagnostics')
    parser.add_argument('--save-low-rollout', action='store_true',
                        help='Append compact decision audits without legacy spatial fields')
    args = parser.parse_args(argv)
    args.output_dir_explicit = args.output_dir is not None
    if args.output_dir is None:
        args.output_dir = model_spec.default_output_dir
    resolve_training_artifacts(args.output_dir, args.checkpoint_dir, args.artifact_suffix)
    if model_spec.configurable_graph_width and args.graph_hidden_dim is not None:
        resolve_graph_hidden_dim(args.graph_hidden_dim)
    config = XorLossConfig(**{key: getattr(args, key) for key in asdict(XorLossConfig())})
    if config.rank_weight:
        raise ValueError('Lrank is disabled: no rank labels collected')
    for field in ('episodes', 'episodes_per_update', 'max_steps', 'hidden_dim', 'update_epochs',
                  'low_minibatch_size', 'low_microbatch_size', 'diagnostic_chunk_size',
                  'torch_threads', 'plot_window', 'max_serve_option_steps',
                  'max_no_candidate_low_replans'):
        if getattr(args, field) <= 0:
            raise ValueError(f'{field} must be positive')
    for field in ('low_actor_lr', 'low_critic_lr', 'max_grad_norm', 'fixed_high_recharge_threshold_kwh'):
        if not np.isfinite(getattr(args, field)) or getattr(args, field) <= 0:
            raise ValueError(f'{field} must be finite and positive')
    if not 0 < args.low_gamma <= 1 or not 0 <= args.low_gae_lambda <= 1:
        raise ValueError('invalid Low discount/GAE lambda')
    if not 0 < args.clip_ratio < 1 or not np.isfinite(args.low_entropy_coef) or args.low_entropy_coef < 0:
        raise ValueError('invalid PPO clipping/entropy coefficient')
    args.low_microbatch_size = min(args.low_microbatch_size, args.low_minibatch_size)
    return args, config


def training_config(args, loss_config, agent, dropout_count, *, model_spec=XOR_MODEL_SPEC):
    """One truth written before rollout and embedded in every checkpoint."""
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update({
        'training_engine_version': TRAINING_ENGINE_VERSION,
        'training_log_schema_version': TRAINING_LOG_SCHEMA_VERSION,
        'training_report_module': 'plot_v15_xorsgcn',
        'curve_panels': [p[0] for p in CURVE_PANELS],
        'curve_actor_loss': 'sample_weighted_PPO_minus_entropy_plus_auxiliary_per_update',
        'curve_critic_loss': 'sample_weighted_half_MSE_per_update',
        'curve_reward': 'undiscounted_episode_routed_Low_reward_per_MCS',
        'business_success_rate': 'success/(success+failure); undefined_if_no_resolved_EV',
        'business_delay': 'mean_wait_time_steps_times_STEP_DURATION_MIN_over_success_and_failure_only',
        'business_profit': 'MCS_order_margin+FCS_EV_only_margin-RC_PRICE*(actual_MCS_dispatch_kwh+actual_MCS_recharge_travel_kwh); exclude_service_travel_already_booked',
        'business_order_profit': 'total_ev_charging_profit preserves historical booked order margin',
        'business_net_profit_field': 'total_ev_charging_net_profit',
        'experiment_version': model_spec.experiment_version, 'graph_model': agent.ARCHITECTURE,
        'graph_aggregation_stage': model_spec.aggregation_stage,
        'graph_aggregation_config': dict(getattr(agent, 'aggregation_config', model_spec.aggregation_config)),
        'graph_layers': agent.graph_layers, 'graph_hidden_dim': agent.graph_hidden_dim,
        'graph_output_dim': agent.graph_output_dim, 'graph_attention_heads': 0,
        'graph_relation_specific_mapping': False, 'graph_feature_schema': agent.feature_schema,
        'auxiliary_loss_config': asdict(loss_config), 'rank_label_source': 'none_Lrank_disabled',
        'reward_design': 'v14_outcome_only_no_manual_spatial_shaping',
        'low_reward_design_version': 'v14_outcome_only',
        'low_candidate_priority_weight': 0., 'low_spatial_opportunity_weight': 0.,
        'reward_class': 'reward_v14.V14OutcomeRewardBuilder',
        'reward_event_and_credit_constants': {name: getattr(reward_constants, name) for name in (
            'MCS_SUCCESS_BASE_CREDIT', 'MCS_SUCCESS_RESCUE_CREDIT',
            'LOW_FCS_ALTERNATIVE_PENALTY', 'LOW_MCS_ALTERNATIVE_PENALTY',
            'LOW_STEP_REWARD_WEIGHT', 'LOW_EVENT_REWARD_WEIGHT',
            'LOW_PROFIT_EVENT_WEIGHT', 'SERVE_MOVE_PENALTY')},
        'high_policy': 'fixed_threshold', 'high_actor_critic_trained': False,
        'high_training_buffer': False, 'legacy_high_boundary_reward_audit': False,
        'legacy_spatial_observations': False, 'iev_observations': False,
        'graph_training_diagnostics': False, 'topology_diagnostics': False,
        'ppo_dropout_policy': PPO_DROPOUT_POLICY,
        'ppo_dropout_disabled_module_count': dropout_count,
        'share_low_graph_snapshots': True, 'memory_low_rollout_residency': 'cpu',
        'memory_low_graph_materialization': 'requested_microbatch_only',
        'cuda_cache_release': 'every_10_complete_ppo_updates',
        'cuda_allocator_config': os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''),
        'curve_frequency': 'every_complete_ppo_update_no_full_csv_reread',
        'checkpoint_selection_window': CHECKPOINT_SELECTION_WINDOW,
        'checkpoint_success_tolerance': CHECKPOINT_SUCCESS_TOLERANCE,
        'serve_quasi_topk_capacity': TOP_K_MCS_CANDIDATES - 1,
        'resolved_device': str(agent.device), 'torch_version': torch.__version__,
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'simulator_changes': 'none', 'observation_audit_columns_0_to_5': 'reserved_not_collected',
    })
    if hasattr(agent, 'graph_input_dim'):
        config.update(graph_input_dim=agent.graph_input_dim, actor_task_dim=agent.task_dim)
    return config


class CheckpointSelector:
    """Original rolling-40 success-then-profit rule, without High statistics."""
    def __init__(self, metadata=None):
        metadata = metadata or {}
        self.state = {key: float(metadata.get(key, -float('inf'))) for key in (
            'best_charge_success_rate', 'best_mcs_profit_within_success_tolerance',
            'selected_checkpoint_success_rate', 'selected_checkpoint_mcs_profit')}

    def observe(self, rows):
        rates = [r['charge_success_rate'] for r in rows]
        score = float(np.mean(rates))
        profit = float(np.mean([r['avg_mcs_profit'] for r in rows]))
        ready = len(rows) >= CHECKPOINT_SELECTION_WINDOW and bool(np.isfinite(rates).all())
        best = False
        if ready:
            previous = self.state['best_charge_success_rate']
            self.state['best_charge_success_rate'] = max(previous, score)
            if score > previous + CHECKPOINT_SUCCESS_TOLERANCE:
                self.state['best_mcs_profit_within_success_tolerance'] = -float('inf')
            best = (score >= self.state['best_charge_success_rate'] - CHECKPOINT_SUCCESS_TOLERANCE
                    and profit > self.state['best_mcs_profit_within_success_tolerance'])
            if best:
                self.state.update(best_mcs_profit_within_success_tolerance=profit,
                    selected_checkpoint_success_rate=score, selected_checkpoint_mcs_profit=profit)
        return {'checkpoint_selection_score': score, 'checkpoint_selection_profit': profit,
                'checkpoint_selection_window_ready': ready, 'is_best_checkpoint_update': best}


def append_rows(path, rows):
    if not rows:
        return
    fields = list(rows[0])
    exists = path.exists()
    if exists:
        with path.open(newline='', encoding='utf-8') as handle:
            if next(csv.reader(handle)) != fields:
                raise ValueError('log schema mismatch: resume into a new output directory')
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def resolve_model_args(args, *, model_spec=XOR_MODEL_SPEC):
    """Resolve new-run/resume dimensions before constructing any model/env."""
    saved = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
    if args.node_features == 'auto':
        args.node_features = checkpoint_feature_version(saved) if saved is not None else 'optimized'
    if model_spec.configurable_graph_width:
        if args.graph_hidden_dim is None and saved is not None:
            args.graph_hidden_dim = saved['graph_hidden_dim']
        args.graph_hidden_dim = resolve_graph_hidden_dim(args.graph_hidden_dim,
                                                        node_features=args.node_features)
        if saved is not None and args.graph_hidden_dim != saved['graph_hidden_dim']:
            raise ValueError('Cannot resume with a different graph_hidden_dim; start a new experiment')
    if model_spec.configurable_gcn_profile:
        saved_profile = model_spec.agent_class.dimensions_from_checkpoint(saved).profile if saved is not None else None
        if args.gcn_dimension_profile is None:
            args.gcn_dimension_profile = saved_profile or ('width32' if args.node_features == 'optimized' else 'legacy')
        if saved_profile is not None and args.gcn_dimension_profile != saved_profile:
            raise ValueError('Cannot resume with a different GCN dimension profile; start a new experiment')
    uses_default_output = not args.output_dir_explicit and args.output_dir == model_spec.default_output_dir
    if uses_default_output and args.node_features == 'optimized':
        args.output_dir = args.output_dir.with_name(args.output_dir.name + '_features_v2')
    if (uses_default_output and model_spec.configurable_graph_width
            and args.graph_hidden_dim != LEGACY_GRAPH_HIDDEN_DIM):
        args.output_dir = args.output_dir.with_name(args.output_dir.name + f'_d{args.graph_hidden_dim}')
    if uses_default_output and model_spec.configurable_gcn_profile and args.gcn_dimension_profile == 'width32':
        args.output_dir = args.output_dir.with_name(args.output_dir.name + '_d32')
    return args


def main(argv=None, *, model_spec=XOR_MODEL_SPEC):
    args, loss_config = parse_args(argv, model_spec=model_spec)
    args = resolve_model_args(args, model_spec=model_spec)
    paths = resolve_training_artifacts(args.output_dir, args.checkpoint_dir, args.artifact_suffix)
    output, checkpoints = paths.output_dir, paths.checkpoint_dir
    args.output_dir, args.checkpoint_dir = output, checkpoints
    log_path = paths.log_path
    existing_config = paths.config_path
    if args.resume is not None and existing_config.exists():
        previous_config = json.loads(existing_config.read_text())
        if previous_config['graph_feature_schema'] != feature_spec(args.node_features)[0]:
            raise ValueError('Output directory uses a different raw feature schema; choose a new directory')
        if (model_spec.configurable_graph_width
                and previous_config.get('graph_hidden_dim') != args.graph_hidden_dim):
            raise ValueError('Output directory uses a different graph_hidden_dim; choose a new directory')
        if model_spec.configurable_gcn_profile:
            previous_profile = previous_config.get('gcn_dimension_profile')
            if previous_profile is None and previous_config.get('graph_input_dim') == 10:
                previous_profile = 'legacy'
            if previous_profile != args.gcn_dimension_profile:
                raise ValueError('Output directory uses a different GCN dimension profile; choose a new directory')
    if args.resume is None:
        ensure_fresh_artifacts(paths)
    if args.resume is not None and log_path.exists():
        with log_path.open(newline='', encoding='utf-8') as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            required = {'training_log_schema_version', *(p[0] for p in CURVE_PANELS)}
            if not required.issubset(fields):
                raise ValueError('legacy log schema: resume the checkpoint into a new output directory')
            if any(row['training_log_schema_version'] != TRAINING_LOG_SCHEMA_VERSION for row in reader):
                raise ValueError('delay/log semantics changed: resume into a new output directory')
            if ('low_preupdate_logprob_max_abs_error' in fields) != args.preupdate_diagnostics:
                raise ValueError('diagnostic logging mode changed: resume into a new output directory')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    device = 'cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu'
    if device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision('high')
    agent = model_spec.agent_class(MCS_CRITIC_STATE_DIM - MCS_HIGH_FEAT_DIM,
        hidden_dim=args.hidden_dim, low_actor_lr=args.low_actor_lr, low_critic_lr=args.low_critic_lr,
        recharge_threshold_kwh=args.fixed_high_recharge_threshold_kwh,
        loss_config=loss_config, device=device, node_features=args.node_features,
        **({'graph_hidden_dim': args.graph_hidden_dim} if model_spec.configurable_graph_width else {}),
        **({'dimension_profile': args.gcn_dimension_profile} if model_spec.configurable_gcn_profile else {}))
    metadata = agent.load(args.resume, load_optimizers=True) if args.resume else {}
    if args.resume:
        previous = metadata.get('config', {})
        for key in ('seed', 'low_gamma', 'low_gae_lambda', 'max_steps',
                    'max_serve_option_steps', 'max_no_candidate_low_replans'):
            if key in previous and previous[key] != getattr(args, key):
                raise ValueError(f'resume environment/GAE configuration differs: {key}')
        for name, requested in (('low_optimizer', args.low_actor_lr), ('low_critic_optimizer', args.low_critic_lr)):
            if getattr(agent, name).param_groups[0]['lr'] != requested:
                raise ValueError('resume learning rate differs from saved optimizer')
    config = training_config(args, loss_config, agent, disable_ppo_dropout(agent), model_spec=model_spec)
    config['output_dir'] = str(output)
    config.update(checkpoint_dir=str(checkpoints), training_log_path=str(log_path),
                  training_config_path=str(paths.config_path), curve_path=str(paths.curve_path))
    output.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    paths.config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    history = pd.read_csv(log_path).to_dict('records') if log_path.exists() else []
    start = int(metadata.get('episode', 0)) + 1
    update = int(metadata.get('update_index', 0))
    selector = CheckpointSelector(metadata)
    last_checkpoint = start - 1
    pending = []
    high = FixedHighSummary()
    low = XorSGCNRolloutBuffer(args.low_gamma, args.low_gae_lambda,
                              share_low_graph_snapshots=True, low_self_state_shared_prefix_dim=1)
    print(f'device={device} engine={TRAINING_ENGINE_VERSION} episodes_per_update={args.episodes_per_update}')
    for episode in range(start, start + args.episodes):
        begun = time.perf_counter()
        row, episode_high, episode_low = collect_episode(agent, args, episode)
        row['timing_rollout_seconds'] = time.perf_counter() - begun
        low.extend_completed(episode_low)
        high.option_count += len(episode_high)
        if args.save_low_rollout:
            append_rows(paths.rollout_path, [{
                'episode': episode, **{field: getattr(t, field) for field in (
                    'decision_id', 'serve_option_id', 'mcs_id', 'low_action', 'selected_candidate_id',
                    'duration_steps', 'option_reward', 'advantage', 'return_target', 'termination_reason')}
            } for t in episode_low.transitions])
        del episode_low
        pending.append(row)
        if len(pending) < args.episodes_per_update and episode < start + args.episodes - 1:
            continue
        update += 1
        agent._training_update_index = update
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats(agent.device)
        metrics = memory_efficient_ppo_update(agent, high, low, args.update_epochs, 1,
            args.low_minibatch_size, args.clip_ratio, 0., args.low_entropy_coef, args.max_grad_norm,
            train_high=False, low_microbatch_size=args.low_microbatch_size,
            diagnostic_chunk_size=args.diagnostic_chunk_size,
            compute_preupdate_diagnostics=args.preupdate_diagnostics, compact_rollout=True,
            sample_weighted_metrics=True)
        metrics.update(release_unused_cuda_cache(agent))
        metrics = training_update_metrics(metrics, preupdate_diagnostics=args.preupdate_diagnostics,
                                          low_sample_count=len(low))
        selected = selector.observe((history + pending)[-CHECKPOINT_SELECTION_WINDOW:])
        for row in pending:
            row.update(metrics)
            row.update(selected)
            row.update({'update_index': update, 'episodes_in_update': len(pending),
                'low_sample_count': len(low), 'training_engine_version': TRAINING_ENGINE_VERSION,
                'training_log_schema_version': TRAINING_LOG_SCHEMA_VERSION,
                'preupdate_diagnostics_enabled': args.preupdate_diagnostics})
        append_rows(log_path, pending)
        history.extend(pending)
        plot_curves(history, paths.curve_path, args.plot_window)
        metadata = {'episode': episode, 'update_index': update, **selector.state, **selected,
                    'checkpoint_selection_metric': 'rolling40_success_then_profit', 'config': config}
        agent.save(checkpoints / 'latest_model.pt', metadata)
        if selected['is_best_checkpoint_update']:
            agent.save(checkpoints / 'best_model.pt', metadata)
        if args.checkpoint_every > 0 and episode - last_checkpoint >= args.checkpoint_every:
            agent.save(checkpoints / f'model_episode_{episode}.pt', metadata)
            last_checkpoint = episode
        print(f'update={update} episode={episode} low_samples={len(low)} '
              f'success={selected["checkpoint_selection_score"]:.4f} '
              f'low_reward={np.mean([r["avg_low_reward"] for r in pending]):.4f}')
        low = XorSGCNRolloutBuffer(args.low_gamma, args.low_gae_lambda,
            share_low_graph_snapshots=True, low_self_state_shared_prefix_dim=1)
        high = FixedHighSummary()
        pending.clear()
    agent.save(checkpoints / f'model_episode_{episode}.pt', metadata)
    print(f'training log: {log_path}')


if __name__ == '__main__':
    main()
