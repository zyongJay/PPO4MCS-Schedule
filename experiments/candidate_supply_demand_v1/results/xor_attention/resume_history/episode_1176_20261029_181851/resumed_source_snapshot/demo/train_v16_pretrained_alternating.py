"""Train v16 with structure pretraining and alternating semantic updates.

Scientific controls retained from v16/v16c:
* unchanged simulator, reward, candidate set and fixed 40 kWh High rule;
* unchanged v15 two-hop global signed graph and v16 one-hop MCS hypermessage;
* Top-2 soft membership with the complete stage-1 structure objective.

The implementation additionally bounds CUDA memory without changing the
logical PPO batch: rollout tensors remain on CPU, diagnostics are chunked and
512-sample logical minibatches use four accumulated 128-sample microbatches.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

import train as base_train
import train_v15 as v15_train
from agent_v16_alternating import V16PretrainedAlternatingMAPPOAgent
from config import COMM_RANGE, MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from memory_efficient_ppo_v16 import memory_efficient_ppo_update
from observation_v16 import (
    FEATURE_SCHEMA,
    ObservationBuilderV16,
    V16_CANDIDATE_DIM,
    V16_LAYOUT,
    V16_SELF_DIM,
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / 'training_results_v16'
PRETRAIN_SNAPSHOT_PATH = (
    PROJECT_DIR
    / 'training_results_v16_structure_overfit'
    / 'fixed_graph_snapshots.npy'
)
PRETRAIN_CHECKPOINT_PATH = OUTPUT_DIR / 'structure_pretrained_initial.pt'

GRAPH_HIDDEN_DIM = 10
GRAPH_LAYERS = 2
ATTENTION_HEADS = 2
LATENT_HYPEREDGE_COUNT = 3
MEMBERSHIP_TEMPERATURE = 0.7

STRUCTURE_BALANCE_WEIGHT = 1e-3
STRUCTURE_ENTROPY_WEIGHT = 1e-4
STRUCTURE_DIVERSITY_WEIGHT = 1e-4
STRUCTURE_OVERLAP_WEIGHT = 1e-2
STRUCTURE_LEARNING_RATE = 3e-4
# A fresh v16 run starts from a random signed encoder.  The earlier 1000-step
# diagnostic started from an already PPO-trained encoder; a controlled fresh
# initialization check showed that 3000 steps are needed for both Actor and
# Critic to reach stable, balanced held-out overlap structure.
STRUCTURE_PRETRAIN_STEPS = 3000
STRUCTURE_PRETRAIN_TRAIN_SNAPSHOTS = 256
STRUCTURE_PRETRAIN_VALIDATION_SNAPSHOTS = 128
STRUCTURE_ALTERNATING_STEPS = 20
STRUCTURE_ALTERNATING_MAX_SNAPSHOTS = 256
STRUCTURE_BATCH_SIZE = 128

DEFAULT_LOW_LOGICAL_MINIBATCH_SIZE = 2048
LOW_MICROBATCH_SIZE = 2048
DIAGNOSTIC_CHUNK_SIZE = 1024
COUNTERFACTUAL_SAMPLE_COUNT = 64
TARGET_TOTAL_EPISODES = 0


_SKIP_PRETRAIN = '--resume' in sys.argv[1:]


class TrainV16PretrainedAlternatingAgent(
    V16PretrainedAlternatingMAPPOAgent
):
    """Base-trainer constructor adapter plus one-time structure pretraining."""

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
            graph_hidden_dim=GRAPH_HIDDEN_DIM,
            graph_layers=GRAPH_LAYERS,
            attention_heads=ATTENTION_HEADS,
            hyperedge_count=LATENT_HYPEREDGE_COUNT,
            membership_temperature=MEMBERSHIP_TEMPERATURE,
            low_actor_lr=(low_actor_lr or 3e-4),
            low_critic_lr=(low_critic_lr or 5e-4),
            structure_lr=STRUCTURE_LEARNING_RATE,
            recharge_threshold_kwh=float(MCS_RECHARGE_THRESHOLD),
            battery_capacity_kwh=float(MCS_BATTERY_CAPACITY),
            device=device,
        )
        if not _SKIP_PRETRAIN:
            if not PRETRAIN_SNAPSHOT_PATH.is_file():
                raise FileNotFoundError(
                    f'missing fixed structure dataset: {PRETRAIN_SNAPSHOT_PATH}'
                )
            print(
                'structure_pretraining=start '
                f'steps={STRUCTURE_PRETRAIN_STEPS} '
                f'dataset={PRETRAIN_SNAPSHOT_PATH}'
            )
            metrics = self.pretrain_structure(
                PRETRAIN_SNAPSHOT_PATH,
                train_count=STRUCTURE_PRETRAIN_TRAIN_SNAPSHOTS,
                validation_count=STRUCTURE_PRETRAIN_VALIDATION_SNAPSHOTS,
                steps=STRUCTURE_PRETRAIN_STEPS,
                batch_size=STRUCTURE_BATCH_SIZE,
                max_grad_norm=0.5,
                balance_weight=STRUCTURE_BALANCE_WEIGHT,
                entropy_weight=STRUCTURE_ENTROPY_WEIGHT,
                diversity_weight=STRUCTURE_DIVERSITY_WEIGHT,
                overlap_weight=STRUCTURE_OVERLAP_WEIGHT,
            )
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            self.save(PRETRAIN_CHECKPOINT_PATH, {
                'episode': 0,
                'update_index': 0,
                'structure_pretraining_only': True,
                'structure_pretraining_metrics': metrics,
            })
            with (OUTPUT_DIR / 'structure_pretraining_metrics.json').open(
                'w', encoding='utf-8'
            ) as handle:
                json.dump(metrics, handle, ensure_ascii=False, indent=2)
            print(
                'structure_pretraining=complete '
                f"actor_val_corr={metrics['actor_pretrain_validation_overlap_correlation']:.4f} "
                f"critic_val_corr={metrics['critic_pretrain_validation_overlap_correlation']:.4f}"
            )


class V16PretrainedAlternatingEnv(v15_train.V15MultiAgentEnv):
    instances = {}

    def __init__(self, seed=42):
        super().__init__(seed)
        self.world.obs_builder = ObservationBuilderV16(self.world)

    def metrics(self):
        result = super().metrics()
        result.update({
            'v16_graph_state_dim': int(V16_LAYOUT.graph_dim),
            'v16_policy_self_dim': int(V16_SELF_DIM),
            'v16_policy_candidate_dim': int(V16_CANDIDATE_DIM),
            'v16_latent_hyperedge_count': int(LATENT_HYPEREDGE_COUNT),
            'v16_membership_temperature': float(MEMBERSHIP_TEMPERATURE),
        })
        return result


def collect_episode(agent, args, episode):
    result = v15_train._collect_episode(agent, args, episode)
    seed = int(args.seed + episode - 1)
    environment = V16PretrainedAlternatingEnv.instances.pop(seed)
    result[0].update(environment.metrics())
    return result


def ppo_update(*args, **kwargs):
    agent = args[0]
    low_buffer = args[2]
    structure_before_ppo = agent.snapshot_structure_parameters()
    ppo_components_before = agent.snapshot_ppo_component_parameters()
    graph_parameters_before = agent.snapshot_graph_parameters()
    metrics = memory_efficient_ppo_update(
        *args,
        **kwargs,
        low_microbatch_size=LOW_MICROBATCH_SIZE,
        diagnostic_chunk_size=DIAGNOSTIC_CHUNK_SIZE,
    )
    metrics.update(agent.structure_parameter_deltas(
        structure_before_ppo, 'ppo'
    ))
    metrics.update(agent.ppo_component_parameter_deltas(
        ppo_components_before
    ))

    structure_before_aux = agent.snapshot_structure_parameters()
    max_grad_norm = float(
        kwargs.get('max_grad_norm', args[9] if len(args) > 9 else 0.5)
    )
    auxiliary_started = time.perf_counter()
    metrics.update(agent.alternating_structure_update(
        low_buffer,
        steps=STRUCTURE_ALTERNATING_STEPS,
        max_samples=STRUCTURE_ALTERNATING_MAX_SNAPSHOTS,
        batch_size=STRUCTURE_BATCH_SIZE,
        max_grad_norm=max_grad_norm,
        seed=16016 + int(metrics.get('low_sample_count', 0)),
        balance_weight=STRUCTURE_BALANCE_WEIGHT,
        entropy_weight=STRUCTURE_ENTROPY_WEIGHT,
        diversity_weight=STRUCTURE_DIVERSITY_WEIGHT,
        overlap_weight=STRUCTURE_OVERLAP_WEIGHT,
    ))
    metrics['timing_structure_auxiliary_seconds'] = float(
        time.perf_counter() - auxiliary_started
    )
    metrics.update(agent.structure_parameter_deltas(
        structure_before_aux, 'auxiliary'
    ))
    metrics.update(agent.graph_parameter_update_diagnostics(
        graph_parameters_before
    ))

    clip_ratio = float(
        kwargs.get('clip_ratio', args[6] if len(args) > 6 else 0.2)
    )
    # Counterfactual metrics do not affect optimization.  A fixed subset keeps
    # their peak bounded; full-rollout policy diagnostics above remain chunked
    # over every sample.
    counterfactual_started = time.perf_counter()
    metrics.update(agent.graph_counterfactual_diagnostics(
        low_buffer, clip_ratio, max_samples=COUNTERFACTUAL_SAMPLE_COUNT
    ))
    metrics.update(agent.hypergraph_counterfactual_diagnostics(
        low_buffer, max_samples=COUNTERFACTUAL_SAMPLE_COUNT
    ))
    metrics['timing_counterfactual_diagnostics_seconds'] = float(
        time.perf_counter() - counterfactual_started
    )
    metrics.update(agent.pop_training_diagnostics())
    metrics.update(agent.structure_pretraining_metrics)
    if agent.device.type == 'cuda':
        metrics.update({
            'cuda_peak_after_aux_and_diagnostics_mb': (
                torch.cuda.max_memory_allocated(agent.device)
                / (1024.0 ** 2)
            ),
            'cuda_reserved_after_aux_and_diagnostics_mb': (
                torch.cuda.memory_reserved(agent.device)
                / (1024.0 ** 2)
            ),
            'cuda_reserved_peak_after_aux_and_diagnostics_mb': (
                torch.cuda.max_memory_reserved(agent.device)
                / (1024.0 ** 2)
            ),
        })
    else:
        metrics.update({
            'cuda_peak_after_aux_and_diagnostics_mb': 0.0,
            'cuda_reserved_after_aux_and_diagnostics_mb': 0.0,
            'cuda_reserved_peak_after_aux_and_diagnostics_mb': 0.0,
        })
    return metrics


def main(argv=None):
    global OUTPUT_DIR, PRETRAIN_CHECKPOINT_PATH, _SKIP_PRETRAIN
    global LOW_MICROBATCH_SIZE, DIAGNOSTIC_CHUNK_SIZE
    global STRUCTURE_ALTERNATING_STEPS, COUNTERFACTUAL_SAMPLE_COUNT
    global TARGET_TOTAL_EPISODES
    arguments = list(sys.argv[1:] if argv is None else argv)

    def consume_integer_option(name: str, current: int) -> int:
        if name not in arguments:
            return int(current)
        index = arguments.index(name)
        if index + 1 >= len(arguments):
            raise ValueError(f'{name} requires an integer value')
        value = int(arguments[index + 1])
        del arguments[index:index + 2]
        if value <= 0:
            raise ValueError(f'{name} must be positive')
        return value

    LOW_MICROBATCH_SIZE = consume_integer_option(
        '--v16-low-microbatch-size', LOW_MICROBATCH_SIZE
    )
    DIAGNOSTIC_CHUNK_SIZE = consume_integer_option(
        '--v16-diagnostic-chunk-size', DIAGNOSTIC_CHUNK_SIZE
    )
    STRUCTURE_ALTERNATING_STEPS = consume_integer_option(
        '--v16-structure-alternating-steps', STRUCTURE_ALTERNATING_STEPS
    )
    COUNTERFACTUAL_SAMPLE_COUNT = consume_integer_option(
        '--v16-counterfactual-samples', COUNTERFACTUAL_SAMPLE_COUNT
    )
    TARGET_TOTAL_EPISODES = consume_integer_option(
        '--target-total-episodes', TARGET_TOTAL_EPISODES
    )
    _SKIP_PRETRAIN = '--resume' in arguments
    if TARGET_TOTAL_EPISODES:
        if '--episodes' in arguments:
            raise ValueError(
                '--target-total-episodes and --episodes cannot be used together'
            )
        completed_episodes = 0
        if '--resume' in arguments:
            resume_index = arguments.index('--resume') + 1
            if resume_index >= len(arguments):
                raise ValueError('--resume requires a checkpoint path')
            resume_checkpoint = torch.load(
                Path(arguments[resume_index]),
                map_location='cpu',
                weights_only=False,
            )
            completed_episodes = int(
                resume_checkpoint.get('metadata', {}).get('episode', 0)
            )
        remaining_episodes = TARGET_TOTAL_EPISODES - completed_episodes
        if remaining_episodes <= 0:
            raise ValueError(
                f'target total episodes {TARGET_TOTAL_EPISODES} already '
                f'reached by checkpoint episode {completed_episodes}'
            )
        arguments.extend(['--episodes', str(remaining_episodes)])
        print(
            f'target_total_episodes={TARGET_TOTAL_EPISODES} '
            f'checkpoint_episode={completed_episodes} '
            f'remaining_episodes={remaining_episodes}'
        )
    if '--fixed-high-threshold' not in arguments:
        arguments.append('--fixed-high-threshold')
    if '--low-minibatch-size' not in arguments:
        arguments.extend([
            '--low-minibatch-size',
            str(DEFAULT_LOW_LOGICAL_MINIBATCH_SIZE),
        ])
    if '--output-dir' not in arguments:
        arguments.extend(['--output-dir', str(OUTPUT_DIR)])
    output_index = arguments.index('--output-dir') + 1
    requested_output = Path(arguments[output_index]).resolve()
    OUTPUT_DIR = requested_output
    PRETRAIN_CHECKPOINT_PATH = OUTPUT_DIR / 'structure_pretrained_initial.pt'
    if (
        '--resume' not in arguments
        and '--help' not in arguments
        and '-h' not in arguments
    ):
        if requested_output.exists():
            known_names = {
                'best_model.pt',
                'latest_model.pt',
                'convergence_curves.png',
                'high_option_rollout.csv',
                'low_option_rollout.csv',
                'training_config.json',
                'training_log.csv',
                'train.log',
                'structure_pretrained_initial.pt',
                'structure_pretraining_metrics.json',
            }
            existing = [
                path for path in requested_output.iterdir()
                if path.is_file() and (
                    path.name in known_names
                    or (
                        path.name.startswith('model_episode_')
                        and path.suffix == '.pt'
                    )
                )
            ]
            if existing:
                archive = requested_output / (
                    'legacy_before_pretrained_alternating_'
                    + datetime.now().strftime('%Y%m%d_%H%M%S')
                )
                archive.mkdir(parents=False, exist_ok=False)
                for path in existing:
                    shutil.move(str(path), str(archive / path.name))
                print(
                    f'archived_previous_v16={archive} '
                    f'file_count={len(existing)}'
                )
    sys.argv = [sys.argv[0], *arguments]
    base_train.MultiAgentEnv = V16PretrainedAlternatingEnv
    base_train.MCSMAPPOAgent = TrainV16PretrainedAlternatingAgent
    base_train.collect_episode = collect_episode
    base_train.ppo_update = ppo_update
    original_parse_args = base_train.parse_args

    def parse_args_with_metadata():
        parsed = original_parse_args()
        parsed.model_version = 'v16_pretrained_alternating'
        parsed.graph_model = (
            'v15_signed_graph_plus_top2_semantic_adaptive_mcs_hypergraph'
        )
        parsed.graph_scope = 'all_10_mcs_5_fcs_300_ev_fixed_node_slots'
        parsed.graph_message_passing = (
            'unchanged_v15_two_hop_signed_then_v16_one_mcs_hyperhop'
        )
        parsed.graph_layers = int(GRAPH_LAYERS)
        parsed.graph_hidden_dim = int(GRAPH_HIDDEN_DIM)
        parsed.graph_attention_heads = int(ATTENTION_HEADS)
        parsed.graph_communication_range_km = float(COMM_RANGE)
        parsed.graph_feature_schema = FEATURE_SCHEMA
        parsed.hypergraph_nodes = '10_mcs_only'
        parsed.hypergraph_count = int(LATENT_HYPEREDGE_COUNT)
        parsed.hypergraph_membership = 'top2_sparse_softmax'
        parsed.hypergraph_membership_temperature = float(
            MEMBERSHIP_TEMPERATURE
        )
        parsed.structure_pretraining = True
        parsed.structure_pretraining_dataset = str(PRETRAIN_SNAPSHOT_PATH)
        parsed.structure_pretraining_steps = int(STRUCTURE_PRETRAIN_STEPS)
        parsed.structure_pretraining_train_snapshots = int(
            STRUCTURE_PRETRAIN_TRAIN_SNAPSHOTS
        )
        parsed.structure_pretraining_validation_snapshots = int(
            STRUCTURE_PRETRAIN_VALIDATION_SNAPSHOTS
        )
        parsed.structure_alternating_steps_per_ppo_update = int(
            STRUCTURE_ALTERNATING_STEPS
        )
        parsed.structure_gradient_routing = (
            'membership_generator_aux_only;'
            'signed_encoder_hypermessage_readout_actor_critic_ppo_only'
        )
        parsed.structure_overlap_weight = float(STRUCTURE_OVERLAP_WEIGHT)
        parsed.structure_balance_weight = float(STRUCTURE_BALANCE_WEIGHT)
        parsed.structure_entropy_weight = float(STRUCTURE_ENTROPY_WEIGHT)
        parsed.structure_diversity_weight = float(
            STRUCTURE_DIVERSITY_WEIGHT
        )
        parsed.memory_rollout_residency = 'cpu'
        parsed.memory_edge_decode = 'lossless_uint8_bit_unpack'
        parsed.memory_diagnostic_chunk_size = int(DIAGNOSTIC_CHUNK_SIZE)
        parsed.memory_low_logical_minibatch_size = int(
            parsed.low_minibatch_size
        )
        parsed.memory_low_microbatch_size = int(LOW_MICROBATCH_SIZE)
        parsed.memory_effective_batch_preserved = True
        parsed.target_total_episodes = int(TARGET_TOTAL_EPISODES)
        parsed.reward_design = 'unchanged_from_v16_v15_v10_onlylow'
        parsed.simulator_changes = 'none'
        parsed.candidate_action_set = 'unchanged_v16_v15_v10_onlylow'
        parsed.fixed_high_threshold = True
        parsed.fixed_high_recharge_threshold_kwh = 40.0
        return parsed

    base_train.parse_args = parse_args_with_metadata
    base_train.main()


if __name__ == '__main__':
    main()
