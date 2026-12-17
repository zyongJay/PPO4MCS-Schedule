"""Fresh v17 training with the common v14 outcome-only Low reward.

This entry point keeps v17's candidate-conditioned hypergraph, its fixed
High rule, structure pretraining and PPO/structure alternation unchanged.  It
only replaces the Low reward and applies the already validated rollout/cache
optimizations used by the v15 outcome-reward experiments.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

# Must precede any import that can import torch.
os.environ.setdefault(
    'PYTORCH_CUDA_ALLOC_CONF',
    'expandable_segments:True,garbage_collection_threshold:0.8',
)

import torch

import train as base_train
import train_v15 as v15_train
import train_v16_pretrained_alternating as v16_train
import train_v17 as v17_train
from agent_v17 import V17CandidateConditionedMAPPOAgent
from config import MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from memory_efficient_ppo_v16 import memory_efficient_ppo_update
from reward_v14 import V14OutcomeRewardBuilder


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / 'training_results_v17_outcome_reward_2000'
)
CUDA_CACHE_RELEASE_INTERVAL_UPDATES = 10


class V17OutcomeRewardEnv(v17_train.V17MultiAgentEnv):
    """v17 observations and unchanged simulator with the outcome reward."""

    instances = {}

    def __init__(self, seed=42):
        super().__init__(seed)
        self.world.reward_builder = V14OutcomeRewardBuilder()


class TrainV17OutcomeAgent(V17CandidateConditionedMAPPOAgent):
    """v17 constructor adapter with diagnostics disabled before pretraining."""

    def __init__(
        self,
        high_state_dim,
        low_self_dim,
        low_candidate_dim,
        critic_state_dim,
        hidden_dim=128,
        actor_lr=3e-4,
        critic_lr=5e-4,
        low_actor_lr=None,
        low_critic_lr=None,
        device='cpu',
    ):
        del low_self_dim, low_candidate_dim, actor_lr, critic_lr
        super().__init__(
            original_global_state_dim=int(critic_state_dim - high_state_dim),
            hidden_dim=hidden_dim,
            graph_hidden_dim=v17_train.GRAPH_HIDDEN_DIM,
            graph_layers=v17_train.GRAPH_LAYERS,
            attention_heads=v17_train.ATTENTION_HEADS,
            hyperedge_count=v17_train.LATENT_HYPEREDGE_COUNT,
            membership_temperature=v17_train.MEMBERSHIP_TEMPERATURE,
            low_actor_lr=(low_actor_lr or 3e-4),
            low_critic_lr=(low_critic_lr or 5e-4),
            structure_lr=v16_train.STRUCTURE_LEARNING_RATE,
            recharge_threshold_kwh=float(MCS_RECHARGE_THRESHOLD),
            battery_capacity_kwh=float(MCS_BATTERY_CAPACITY),
            device=device,
        )
        # Pure telemetry; it has no effect on node encoding, graph messages,
        # memberships, action probabilities, values, gradients or rewards.
        self.set_graph_diagnostics_enabled(False)
        if not v17_train._SKIP_PRETRAIN:
            if not v17_train.PRETRAIN_SNAPSHOT_PATH.is_file():
                raise FileNotFoundError(
                    'missing fixed structure dataset: '
                    f'{v17_train.PRETRAIN_SNAPSHOT_PATH}'
                )
            print(
                'v17_structure_pretraining=start '
                f'steps={v17_train.STRUCTURE_PRETRAIN_STEPS} '
                f'dataset={v17_train.PRETRAIN_SNAPSHOT_PATH}'
            )
            metrics = self.pretrain_structure(
                v17_train.PRETRAIN_SNAPSHOT_PATH,
                train_count=v17_train.STRUCTURE_PRETRAIN_TRAIN_SNAPSHOTS,
                validation_count=(
                    v17_train.STRUCTURE_PRETRAIN_VALIDATION_SNAPSHOTS
                ),
                steps=v17_train.STRUCTURE_PRETRAIN_STEPS,
                batch_size=v17_train.STRUCTURE_BATCH_SIZE,
                max_grad_norm=0.5,
                balance_weight=v16_train.STRUCTURE_BALANCE_WEIGHT,
                entropy_weight=v16_train.STRUCTURE_ENTROPY_WEIGHT,
                diversity_weight=v16_train.STRUCTURE_DIVERSITY_WEIGHT,
                overlap_weight=v16_train.STRUCTURE_OVERLAP_WEIGHT,
            )
            v17_train.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            self.save(v17_train.PRETRAIN_CHECKPOINT_PATH, {
                'episode': 0,
                'update_index': 0,
                'structure_pretraining_only': True,
                'structure_pretraining_metrics': metrics,
            })
            metrics_path = (
                v17_train.OUTPUT_DIR / 'structure_pretraining_metrics.json'
            )
            metrics_path.write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2),
                encoding='utf-8',
            )
            print(
                'v17_structure_pretraining=complete '
                f"actor_val_corr={metrics['actor_pretrain_validation_overlap_correlation']:.4f} "
                f"critic_val_corr={metrics['critic_pretrain_validation_overlap_correlation']:.4f}"
            )


def collect_episode(agent, args, episode):
    result = v15_train._collect_episode(agent, args, episode)
    environment = V17OutcomeRewardEnv.instances.pop(
        int(args.seed + episode - 1)
    )
    result[0].update(environment.metrics())
    return result


def _release_unused_cuda_cache(agent) -> dict[str, float | int]:
    """Return inactive allocator blocks every ten completed PPO updates."""
    update_count = int(getattr(agent, '_training_update_index', 1))
    if agent.device.type != 'cuda':
        return {
            'cuda_cache_release_interval_updates': (
                CUDA_CACHE_RELEASE_INTERVAL_UPDATES
            ),
            'cuda_cache_release_update_count': update_count,
            'cuda_cache_release_triggered': 0,
            'cuda_allocated_after_update_mb': 0.0,
            'cuda_reserved_before_cache_release_mb': 0.0,
            'cuda_reserved_after_cache_release_mb': 0.0,
            'cuda_cache_released_mb': 0.0,
        }
    reserved_before = int(torch.cuda.memory_reserved(agent.device))
    release = update_count % CUDA_CACHE_RELEASE_INTERVAL_UPDATES == 0
    if release:
        gc.collect()
        torch.cuda.synchronize(agent.device)
        torch.cuda.empty_cache()
        torch.cuda.synchronize(agent.device)
    reserved_after = int(torch.cuda.memory_reserved(agent.device))
    megabyte = 1024.0 ** 2
    return {
        'cuda_cache_release_interval_updates': (
            CUDA_CACHE_RELEASE_INTERVAL_UPDATES
        ),
        'cuda_cache_release_update_count': update_count,
        'cuda_cache_release_triggered': int(release),
        'cuda_allocated_after_update_mb': float(
            torch.cuda.memory_allocated(agent.device) / megabyte
        ),
        'cuda_reserved_before_cache_release_mb': float(
            reserved_before / megabyte
        ),
        'cuda_reserved_after_cache_release_mb': float(
            reserved_after / megabyte
        ),
        'cuda_cache_released_mb': float(
            max(reserved_before - reserved_after, 0) / megabyte
        ),
    }


def ppo_update_with_acceleration(*args, **kwargs):
    """Keep the v17 optimizer; omit only non-learning graph telemetry."""
    agent = args[0]
    low_buffer = args[2]
    metrics = memory_efficient_ppo_update(
        *args,
        **kwargs,
        low_microbatch_size=v16_train.LOW_MICROBATCH_SIZE,
        diagnostic_chunk_size=v16_train.DIAGNOSTIC_CHUNK_SIZE,
    )
    max_grad_norm = float(
        kwargs.get('max_grad_norm', args[9] if len(args) > 9 else 0.5)
    )
    auxiliary_started = time.perf_counter()
    metrics.update(agent.alternating_structure_update(
        low_buffer,
        steps=v16_train.STRUCTURE_ALTERNATING_STEPS,
        max_samples=v16_train.STRUCTURE_ALTERNATING_MAX_SNAPSHOTS,
        batch_size=v16_train.STRUCTURE_BATCH_SIZE,
        max_grad_norm=max_grad_norm,
        seed=16016 + int(metrics.get('low_sample_count', 0)),
        balance_weight=v16_train.STRUCTURE_BALANCE_WEIGHT,
        entropy_weight=v16_train.STRUCTURE_ENTROPY_WEIGHT,
        diversity_weight=v16_train.STRUCTURE_DIVERSITY_WEIGHT,
        overlap_weight=v16_train.STRUCTURE_OVERLAP_WEIGHT,
    ))
    metrics['timing_structure_auxiliary_seconds'] = float(
        time.perf_counter() - auxiliary_started
    )
    # Parameter-delta snapshots and graph/counterfactual probes are strictly
    # post-update observability work, not part of either optimizer.
    metrics['graph_training_diagnostics_enabled'] = 0
    metrics['graph_counterfactual_diagnostics_enabled'] = 0
    metrics['parameter_delta_diagnostics_enabled'] = 0
    metrics.update(agent.structure_pretraining_metrics)
    if agent.device.type == 'cuda':
        megabyte = 1024.0 ** 2
        metrics.update({
            'cuda_peak_after_aux_and_diagnostics_mb': float(
                torch.cuda.max_memory_allocated(agent.device) / megabyte
            ),
            'cuda_reserved_after_aux_and_diagnostics_mb': float(
                torch.cuda.memory_reserved(agent.device) / megabyte
            ),
            'cuda_reserved_peak_after_aux_and_diagnostics_mb': float(
                torch.cuda.max_memory_reserved(agent.device) / megabyte
            ),
        })
    else:
        metrics.update({
            'cuda_peak_after_aux_and_diagnostics_mb': 0.0,
            'cuda_reserved_after_aux_and_diagnostics_mb': 0.0,
            'cuda_reserved_peak_after_aux_and_diagnostics_mb': 0.0,
        })
    metrics.update(_release_unused_cuda_cache(agent))
    return metrics


def _output_dir(arguments: list[str]) -> Path:
    for index, value in enumerate(arguments):
        if value == '--output-dir' and index + 1 < len(arguments):
            return Path(arguments[index + 1]).resolve()
    return DEFAULT_OUTPUT_DIR.resolve()


def _write_metadata(output_dir: Path) -> None:
    path = output_dir / 'training_config.json'
    if not path.is_file():
        return
    config = json.loads(path.read_text(encoding='utf-8'))
    config.update({
        'reward_design': 'v14_outcome_only_no_manual_spatial_shaping',
        'low_reward_design_version': 'v14_outcome_only',
        'manual_spatial_reward_terms': {
            'candidate_urgency_attraction_priority': False,
            'spatial_desirability_difference': False,
            'attraction_competition_reward': False,
            'spatial_wait_opportunity_penalty': False,
        },
        'retained_low_reward_terms': [
            'actual_mcs_success_with_delayed_responsibility_credit',
            'attributed_controllable_failure',
            'realised_mcs_profit',
            'movement_energy_cost',
            'nonspatial_voluntary_wait_persistence_cost',
            'safety_events',
        ],
        'graph_training_diagnostics': 'disabled_after_ablation_validation',
        'graph_counterfactual_diagnostics': 'disabled',
        'parameter_delta_diagnostics': 'disabled',
        'share_low_graph_snapshots': True,
        'low_self_state_shared_prefix_dim': 1,
        'cuda_allocator_config': os.environ.get(
            'PYTORCH_CUDA_ALLOC_CONF', ''
        ),
        'cuda_cache_release': 'every_10_complete_ppo_updates',
        'reward_experiment_change': (
            'same v17 architecture/simulator/candidates/PPO/structure '
            'training, with the common v14 outcome-only Low reward'
        ),
    })
    path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8'
    )


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if '--fixed-high-threshold' not in arguments:
        arguments.append('--fixed-high-threshold')
    if '--low-minibatch-size' not in arguments:
        arguments.extend([
            '--low-minibatch-size',
            str(v17_train.DEFAULT_LOW_LOGICAL_MINIBATCH_SIZE),
        ])
    if '--output-dir' not in arguments:
        arguments.extend(['--output-dir', str(DEFAULT_OUTPUT_DIR)])
    output_dir = _output_dir(arguments)
    if output_dir.exists() and '--resume' not in arguments:
        known_artifacts = list(output_dir.glob('model_episode_*.pt'))
        known_artifacts += [
            output_dir / name for name in (
                'latest_model.pt', 'best_model.pt', 'training_log.csv'
            ) if (output_dir / name).exists()
        ]
        if known_artifacts:
            raise FileExistsError(
                f'refusing to overwrite existing fresh run: {output_dir}'
            )
    v17_train.OUTPUT_DIR = output_dir
    v17_train.PRETRAIN_CHECKPOINT_PATH = (
        output_dir / 'structure_pretrained_initial.pt'
    )
    v17_train._SKIP_PRETRAIN = '--resume' in arguments
    sys.argv = [sys.argv[0], *arguments]

    base_train.RewardBuilder = V14OutcomeRewardBuilder
    base_train.MultiAgentEnv = V17OutcomeRewardEnv
    base_train.MCSMAPPOAgent = TrainV17OutcomeAgent
    base_train.collect_episode = collect_episode
    base_train.ppo_update = ppo_update_with_acceleration
    original_parse_args = base_train.parse_args

    def parse_args_with_metadata():
        parsed = original_parse_args()
        parsed.model_version = 'v17_candidate_conditioned_hypergraph_outcome_reward'
        parsed.graph_model = (
            'v16_semantic_top2_hypergraph_candidate_conditioned_readout'
        )
        parsed.graph_scope = 'all_10_mcs_5_fcs_300_ev_fixed_node_slots'
        parsed.graph_message_passing = (
            'v15_two_hop_signed_then_candidate_conditioned_mcs_hypermessage'
        )
        parsed.graph_layers = int(v17_train.GRAPH_LAYERS)
        parsed.graph_hidden_dim = int(v17_train.GRAPH_HIDDEN_DIM)
        parsed.graph_attention_heads = int(v17_train.ATTENTION_HEADS)
        parsed.graph_feature_schema = v17_train.FEATURE_SCHEMA
        parsed.hypergraph_nodes = '10_mcs_only'
        parsed.hypergraph_count = int(v17_train.LATENT_HYPEREDGE_COUNT)
        parsed.hypergraph_membership = 'v16_top2_sparse_softmax'
        parsed.hypergraph_membership_temperature = float(
            v17_train.MEMBERSHIP_TEMPERATURE
        )
        parsed.hypergraph_message_readout = 'candidate_conditioned_m_i_e'
        parsed.hypergraph_candidate_relevance = (
            'other_mcs_can_reach_exact_candidate_quasi'
        )
        parsed.structure_pretraining = True
        parsed.structure_pretraining_dataset = str(
            v17_train.PRETRAIN_SNAPSHOT_PATH
        )
        parsed.structure_pretraining_steps = int(
            v17_train.STRUCTURE_PRETRAIN_STEPS
        )
        parsed.structure_alternating_steps_per_ppo_update = int(
            v16_train.STRUCTURE_ALTERNATING_STEPS
        )
        parsed.structure_gradient_routing = (
            'membership_generator_aux_only;'
            'signed_encoder_candidate_hypermessage_actor_critic_ppo_only'
        )
        parsed.memory_rollout_residency = 'cpu'
        parsed.memory_edge_decode = 'lossless_uint8_bit_unpack'
        parsed.memory_diagnostic_chunk_size = int(
            v16_train.DIAGNOSTIC_CHUNK_SIZE
        )
        parsed.memory_low_logical_minibatch_size = int(
            parsed.low_minibatch_size
        )
        parsed.memory_low_microbatch_size = int(v16_train.LOW_MICROBATCH_SIZE)
        parsed.memory_effective_batch_preserved = True
        parsed.graph_training_diagnostics = 'disabled_after_ablation_validation'
        parsed.share_low_graph_snapshots = True
        parsed.low_self_state_shared_prefix_dim = 1
        parsed.cuda_allocator_config = os.environ.get(
            'PYTORCH_CUDA_ALLOC_CONF', ''
        )
        parsed.cuda_cache_release = 'every_10_complete_ppo_updates'
        parsed.reward_design = 'v14_outcome_only_no_manual_spatial_shaping'
        parsed.simulator_changes = 'none'
        parsed.candidate_action_set = 'unchanged_v16_v15_v10_onlylow'
        parsed.fixed_high_threshold = True
        parsed.fixed_high_recharge_threshold_kwh = 40.0
        return parsed

    base_train.parse_args = parse_args_with_metadata
    base_train.main()
    _write_metadata(output_dir)


if __name__ == '__main__':
    main()
