"""Train v17_hypergraph with outcome reward and fresh structural pretraining.

Example: .venv/bin/python demo/train_v17_hypergraph.py --episodes 2000 --device cuda
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault(
    'PYTORCH_CUDA_ALLOC_CONF',
    'expandable_segments:True,garbage_collection_threshold:0.8',
)

import numpy as np
import torch

import train as base_train
import train_v15 as v15_train
import train_v16_pretrained_alternating as structure_train
from agent_v17_hypergraph import V17HypergraphMAPPOAgent
from config import MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from memory_efficient_ppo_v16 import memory_efficient_ppo_update
from observation_v17_hypergraph import (
    FEATURE_SCHEMA, ObservationBuilderV17Hypergraph,
    V17_HYPERGRAPH_SELF_DIM, V17_HYPERGRAPH_CANDIDATE_DIM,
)
from reward_v14 import V14OutcomeRewardBuilder
from train_v14 import V14MultiAgentEnv
from train_v15_outcome_reward import _write_metadata as write_outcome_metadata


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / 'training_results_v17_hypergraph'
RUN_OPTIONS = None


class V17HypergraphEnv(V14MultiAgentEnv):
    instances = {}

    def __init__(self, seed=42):
        super().__init__(seed)
        self.world.obs_builder = ObservationBuilderV17Hypergraph(self.world)
        self.world.reward_builder = V14OutcomeRewardBuilder()

    def metrics(self):
        return {
            'target_conflict_rate': self.target_conflict_numerator / max(self.target_conflict_denominator, 1),
            'raw_sample_target_conflict_rate': self.target_conflict_numerator / max(self.target_conflict_denominator, 1),
            'spatial_conflict_rate': self.spatial_conflict_numerator / max(self.spatial_conflict_denominator, 1),
            'reservation_reassignment_rate': 0.0,
            'stay_due_to_reservation_rate': 0.0,
            'v17_hypergraph_policy_self_dim': V17_HYPERGRAPH_SELF_DIM,
            'v17_hypergraph_policy_candidate_dim': V17_HYPERGRAPH_CANDIDATE_DIM,
        }


def collect_episode(agent, args, episode):
    result = v15_train._collect_episode(agent, args, episode)
    environment = V17HypergraphEnv.instances.pop(int(args.seed + episode - 1))
    result[0].update(environment.metrics())
    return result


def collect_pretraining_snapshots(agent, args):
    """Dedicated deterministic collection with no PPO/structure updates.

    Sampling is from the freshly initialized policy.  RNG states and module
    modes are restored so collecting data does not advance the RL RNG stream.
    """
    required = args.hypergraph_train_snapshots + args.hypergraph_validation_snapshots
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    actor_training, critic_training = agent.low_actor.training, agent.low_critic.training
    cuda_devices = [agent.device.index or 0] if agent.device.type == 'cuda' else []
    seen, snapshots, rows = set(), [], []
    collection_args = copy.copy(args)
    collection_args.seed = args.hypergraph_collection_seed
    collection_args.max_steps = args.hypergraph_collection_max_steps
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            random.seed(args.hypergraph_collection_seed)
            np.random.seed(args.hypergraph_collection_seed)
            torch.manual_seed(args.hypergraph_collection_seed)
            agent.eval()
            for episode in range(1, args.hypergraph_collection_max_episodes + 1):
                before = len(snapshots)
                _row, _high, low = collect_episode(agent, collection_args, episode)
                for transition in low.transitions:
                    state = low._materialize_low_self_state(
                        transition.low_self_state, transition.shared_state_id
                    )
                    key = state[1:].tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                    canonical = state.copy()
                    canonical[0] = 0.0
                    snapshots.append(canonical)
                    if len(snapshots) == required:
                        break
                rows.append({
                    'seed': int(collection_args.seed + episode - 1),
                    'new_unique_snapshots': len(snapshots) - before,
                    'total_unique_snapshots': len(snapshots),
                })
                print(f'v17_hypergraph_snapshot_collection={len(snapshots)}/{required}', flush=True)
                if len(snapshots) == required:
                    break
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        agent.low_actor.train(actor_training)
        agent.low_critic.train(critic_training)
    if len(snapshots) < required:
        raise RuntimeError(
            f'collected {len(snapshots)} unique snapshots, {required} required; '
            'increase --hypergraph-collection-max-steps or --hypergraph-collection-max-episodes'
        )
    data = np.stack(snapshots)
    np.random.default_rng(args.hypergraph_collection_seed).shuffle(data, axis=0)
    path = args.output_dir / 'fixed_local_snapshots.npy'
    np.save(path, data, allow_pickle=False)
    (args.output_dir / 'snapshot_collection.json').write_text(json.dumps({
        'feature_schema': FEATURE_SCHEMA,
        'source': 'fresh_random_v17_hypergraph_policy_no_rl_updates',
        'collection_seed': args.hypergraph_collection_seed,
        'unique_snapshot_count': len(data),
        'train_count': args.hypergraph_train_snapshots,
        'validation_count': args.hypergraph_validation_snapshots,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'episodes': rows,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    return path


class TrainV17HypergraphAgent(V17HypergraphMAPPOAgent):
    def __init__(self, high_state_dim, low_self_dim, low_candidate_dim,
                 critic_state_dim, hidden_dim=128, actor_lr=3e-4,
                 critic_lr=5e-4, low_actor_lr=None, low_critic_lr=None, device='cpu'):
        del low_self_dim, low_candidate_dim, actor_lr, critic_lr
        super().__init__(
            original_global_state_dim=int(critic_state_dim - high_state_dim),
            hidden_dim=hidden_dim, graph_hidden_dim=10, hyperedge_count=3,
            membership_temperature=0.7,
            low_actor_lr=low_actor_lr or 3e-4, low_critic_lr=low_critic_lr or 5e-4,
            structure_lr=structure_train.STRUCTURE_LEARNING_RATE,
            recharge_threshold_kwh=MCS_RECHARGE_THRESHOLD,
            battery_capacity_kwh=MCS_BATTERY_CAPACITY, device=device,
        )
        args = RUN_OPTIONS
        if args is None:
            raise RuntimeError('training adapter must be constructed through main()')
        if args.resume is not None:
            # The base trainer will load all four optimizer states.
            return
        path = args.hypergraph_pretrain_snapshots or (args.output_dir / 'fixed_local_snapshots.npy')
        if not path.is_file():
            if args.hypergraph_pretrain_snapshots is not None:
                raise FileNotFoundError(path)
            path = collect_pretraining_snapshots(self, args)
        print(f'v17_hypergraph_structure_pretraining=start steps={args.hypergraph_pretrain_steps}', flush=True)
        metrics = self.pretrain_structure(
            path, train_count=args.hypergraph_train_snapshots,
            validation_count=args.hypergraph_validation_snapshots,
            steps=args.hypergraph_pretrain_steps,
            batch_size=structure_train.STRUCTURE_BATCH_SIZE,
            max_grad_norm=args.max_grad_norm,
            balance_weight=structure_train.STRUCTURE_BALANCE_WEIGHT,
            entropy_weight=structure_train.STRUCTURE_ENTROPY_WEIGHT,
            diversity_weight=structure_train.STRUCTURE_DIVERSITY_WEIGHT,
            overlap_weight=structure_train.STRUCTURE_OVERLAP_WEIGHT,
        )
        self.save(args.output_dir / 'structure_pretrained_initial.pt', {
            'episode': 0, 'update_index': 0, 'structure_pretraining_only': True,
            'structure_pretraining_metrics': metrics,
        })
        (args.output_dir / 'structure_pretraining_metrics.json').write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        print('v17_hypergraph_structure_pretraining=complete '
              f"actor_val_corr={metrics['actor_pretrain_validation_overlap_correlation']:.4f} "
              f"critic_val_corr={metrics['critic_pretrain_validation_overlap_correlation']:.4f}", flush=True)


def ppo_update_with_acceleration(*args, **kwargs):
    metrics = memory_efficient_ppo_update(
        *args, **kwargs,
        low_microbatch_size=RUN_OPTIONS.hypergraph_low_microbatch_size,
        diagnostic_chunk_size=RUN_OPTIONS.hypergraph_diagnostic_chunk_size,
    )
    metrics.update(args[0].alternating_structure_update(
        args[2], steps=RUN_OPTIONS.hypergraph_structure_steps,
        max_samples=structure_train.STRUCTURE_ALTERNATING_MAX_SNAPSHOTS,
        batch_size=structure_train.STRUCTURE_BATCH_SIZE,
        max_grad_norm=float(kwargs.get('max_grad_norm', args[9] if len(args) > 9 else 0.5)),
        seed=16016 + int(metrics.get('low_sample_count', 0)),
        balance_weight=structure_train.STRUCTURE_BALANCE_WEIGHT,
        entropy_weight=structure_train.STRUCTURE_ENTROPY_WEIGHT,
        diversity_weight=structure_train.STRUCTURE_DIVERSITY_WEIGHT,
        overlap_weight=structure_train.STRUCTURE_OVERLAP_WEIGHT,
    ))
    metrics['graph_training_diagnostics_enabled'] = 0
    metrics.update(v15_train.release_unused_cuda_cache(args[0]))
    return metrics


def _extra_options(arguments):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--hypergraph-pretrain-snapshots', type=Path)
    parser.add_argument('--hypergraph-pretrain-steps', type=int, default=3000)
    parser.add_argument('--hypergraph-train-snapshots', type=int, default=256)
    parser.add_argument('--hypergraph-validation-snapshots', type=int, default=128)
    parser.add_argument('--hypergraph-collection-seed', type=int, default=6100)
    parser.add_argument('--hypergraph-collection-max-steps', type=int, default=80)
    parser.add_argument('--hypergraph-collection-max-episodes', type=int, default=12)
    parser.add_argument('--hypergraph-structure-steps', type=int, default=20)
    parser.add_argument('--hypergraph-low-microbatch-size', type=int, default=128)
    parser.add_argument('--hypergraph-diagnostic-chunk-size', type=int, default=128)
    extra, remaining = parser.parse_known_args(arguments)
    if '--help' in arguments or '-h' in arguments:
        print('v17_hypergraph additional options:\n' + parser.format_help())
    return extra, remaining


def main(argv=None):
    global RUN_OPTIONS
    arguments = list(sys.argv[1:] if argv is None else argv)
    extra, arguments = _extra_options(arguments)
    if '--fixed-high-threshold' not in arguments:
        arguments.append('--fixed-high-threshold')
    for name, value in (('--episodes', 2000), ('--low-minibatch-size', 2048),
                        ('--output-dir', DEFAULT_OUTPUT_DIR)):
        if name not in arguments:
            arguments.extend([name, str(value)])
    sys.argv = [sys.argv[0], *arguments]
    base_train.RewardBuilder = V14OutcomeRewardBuilder
    base_train.MultiAgentEnv = V17HypergraphEnv
    base_train.MCSMAPPOAgent = TrainV17HypergraphAgent
    base_train.collect_episode = collect_episode
    base_train.ppo_update = ppo_update_with_acceleration
    original_parse = base_train.parse_args

    def parse_args_with_metadata():
        global RUN_OPTIONS
        parsed = original_parse()
        for name, value in vars(extra).items():
            setattr(parsed, name, value)
            if name not in ('hypergraph_pretrain_snapshots', 'hypergraph_collection_seed') and value <= 0:
                raise ValueError(f'{name} must be positive')
        parsed.output_dir = parsed.output_dir.resolve()
        if parsed.hypergraph_pretrain_snapshots is not None:
            parsed.hypergraph_pretrain_snapshots = parsed.hypergraph_pretrain_snapshots.resolve()
        if parsed.hypergraph_low_microbatch_size > parsed.low_minibatch_size:
            raise ValueError('microbatch cannot exceed logical Low minibatch')
        if parsed.resume is None and any((parsed.output_dir / name).exists() for name in (
            'training_log.csv', 'latest_model.pt', 'best_model.pt'
        )):
            raise FileExistsError(f'existing run requires --resume: {parsed.output_dir}')
        parsed.output_dir.mkdir(parents=True, exist_ok=True)
        parsed.model_version = 'v17_hypergraph'
        parsed.graph_model = V17HypergraphMAPPOAgent.ARCHITECTURE
        parsed.graph_feature_schema = FEATURE_SCHEMA
        parsed.signed_graph_enabled = False
        parsed.graph_layers = 0
        parsed.graph_hidden_dim = 10
        parsed.hypergraph_count = 3
        parsed.hypergraph_membership = 'top2_sparse_softmax'
        parsed.hypergraph_membership_temperature = 0.7
        parsed.hypergraph_message_readout = 'candidate_conditioned_m_i_e'
        parsed.structure_pretraining = True
        parsed.structure_pretraining_dataset = str(parsed.hypergraph_pretrain_snapshots or (
            parsed.output_dir / 'fixed_local_snapshots.npy'
        ))
        parsed.structure_pretraining_steps = parsed.hypergraph_pretrain_steps
        parsed.structure_alternating_steps_per_ppo_update = parsed.hypergraph_structure_steps
        parsed.structure_gradient_routing = 'membership_generator_aux_only;local_encoder_candidate_hypermessage_ppo_only'
        parsed.reward_design = 'v14_outcome_only_no_manual_spatial_shaping'
        parsed.share_low_graph_snapshots = True
        parsed.low_self_state_shared_prefix_dim = 1
        parsed.memory_rollout_residency = 'cpu'
        parsed.memory_low_logical_minibatch_size = parsed.low_minibatch_size
        parsed.memory_low_microbatch_size = parsed.hypergraph_low_microbatch_size
        parsed.memory_effective_batch_preserved = True
        parsed.graph_training_diagnostics = 'disabled_after_ablation_validation'
        parsed.cuda_allocator_config = os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')
        parsed.cuda_cache_release = 'every_10_complete_ppo_updates'
        parsed.fixed_high_recharge_threshold_kwh = 40.0
        parsed.simulator_changes = 'none'
        RUN_OPTIONS = parsed
        return parsed

    base_train.parse_args = parse_args_with_metadata
    base_train.main()
    write_outcome_metadata(RUN_OPTIONS.output_dir)
    path = RUN_OPTIONS.output_dir / 'training_config.json'
    config = json.loads(path.read_text(encoding='utf-8'))
    config['reward_experiment_change'] = 'v17_hypergraph_local_observation_frontend_with_common_outcome_reward'
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
