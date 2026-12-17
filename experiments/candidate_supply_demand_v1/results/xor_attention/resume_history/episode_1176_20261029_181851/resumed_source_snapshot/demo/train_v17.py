"""Train v17: v16 semantic topology plus candidate-conditioned messages.

Scientific controls retained from v16:
* unchanged simulator, reward, candidate action set and fixed 40 kWh High rule;
* unchanged v15 two-hop signed graph and v16 Top-2 membership generator;
* unchanged structure snapshot pretraining and PPO/structure alternation.

The sole representation change is m_i -> m_{i,e}: another MCS contributes to
candidate e only when it can also reach that exact current quasi target.
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch

import train as base_train
import train_v15 as v15_train
import train_v16_pretrained_alternating as v16_train
from agent_v17 import V17CandidateConditionedMAPPOAgent
from config import COMM_RANGE, MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from observation_v17 import (
    FEATURE_SCHEMA,
    ObservationBuilderV17,
    V17_CANDIDATE_DIM,
    V17_LAYOUT,
    V17_SELF_DIM,
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / 'training_results_v17'
PRETRAIN_SNAPSHOT_PATH = (
    PROJECT_DIR
    / 'training_results_v16_structure_overfit'
    / 'fixed_graph_snapshots.npy'
)
PRETRAIN_CHECKPOINT_PATH = OUTPUT_DIR / 'structure_pretrained_initial.pt'

GRAPH_HIDDEN_DIM = v16_train.GRAPH_HIDDEN_DIM
GRAPH_LAYERS = v16_train.GRAPH_LAYERS
ATTENTION_HEADS = v16_train.ATTENTION_HEADS
LATENT_HYPEREDGE_COUNT = v16_train.LATENT_HYPEREDGE_COUNT
MEMBERSHIP_TEMPERATURE = v16_train.MEMBERSHIP_TEMPERATURE
STRUCTURE_PRETRAIN_STEPS = v16_train.STRUCTURE_PRETRAIN_STEPS
STRUCTURE_PRETRAIN_TRAIN_SNAPSHOTS = (
    v16_train.STRUCTURE_PRETRAIN_TRAIN_SNAPSHOTS
)
STRUCTURE_PRETRAIN_VALIDATION_SNAPSHOTS = (
    v16_train.STRUCTURE_PRETRAIN_VALIDATION_SNAPSHOTS
)
STRUCTURE_BATCH_SIZE = v16_train.STRUCTURE_BATCH_SIZE
DEFAULT_LOW_LOGICAL_MINIBATCH_SIZE = (
    v16_train.DEFAULT_LOW_LOGICAL_MINIBATCH_SIZE
)

_SKIP_PRETRAIN = '--resume' in sys.argv[1:]


class TrainV17Agent(V17CandidateConditionedMAPPOAgent):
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
            structure_lr=v16_train.STRUCTURE_LEARNING_RATE,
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
                'v17_structure_pretraining=start '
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
                balance_weight=v16_train.STRUCTURE_BALANCE_WEIGHT,
                entropy_weight=v16_train.STRUCTURE_ENTROPY_WEIGHT,
                diversity_weight=v16_train.STRUCTURE_DIVERSITY_WEIGHT,
                overlap_weight=v16_train.STRUCTURE_OVERLAP_WEIGHT,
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
                'v17_structure_pretraining=complete '
                f"actor_val_corr={metrics['actor_pretrain_validation_overlap_correlation']:.4f} "
                f"critic_val_corr={metrics['critic_pretrain_validation_overlap_correlation']:.4f}"
            )


class V17MultiAgentEnv(v15_train.V15MultiAgentEnv):
    instances = {}

    def __init__(self, seed=42):
        super().__init__(seed)
        self.world.obs_builder = ObservationBuilderV17(self.world)

    def metrics(self):
        result = super().metrics()
        result.update({
            'v17_graph_state_dim': int(V17_LAYOUT.graph_dim),
            'v17_policy_self_dim': int(V17_SELF_DIM),
            'v17_policy_candidate_dim': int(V17_CANDIDATE_DIM),
            'v17_latent_hyperedge_count': int(LATENT_HYPEREDGE_COUNT),
            'v17_membership_temperature': float(MEMBERSHIP_TEMPERATURE),
        })
        return result


def collect_episode(agent, args, episode):
    result = v15_train._collect_episode(agent, args, episode)
    seed = int(args.seed + episode - 1)
    environment = V17MultiAgentEnv.instances.pop(seed)
    result[0].update(environment.metrics())
    return result


def ppo_update(*args, **kwargs):
    metrics = v16_train.ppo_update(*args, **kwargs)
    agent = args[0]
    if agent.device.type == 'cuda':
        # Return inactive allocator blocks after each complete PPO/auxiliary
        # update.  This affects only future v17 processes; an already-running
        # interpreter keeps the previously loaded function implementation.
        torch.cuda.empty_cache()
        metrics['cuda_reserved_after_empty_cache_mb'] = (
            torch.cuda.memory_reserved(agent.device) / (1024.0 ** 2)
        )
    else:
        metrics['cuda_reserved_after_empty_cache_mb'] = 0.0
    return metrics


def _archive_existing_training_files(output_dir: Path) -> None:
    if not output_dir.exists():
        return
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
        path for path in output_dir.iterdir()
        if path.is_file() and (
            path.name in known_names
            or (
                path.name.startswith('model_episode_')
                and path.suffix == '.pt'
            )
        )
    ]
    if not existing:
        return
    archive = output_dir / (
        'legacy_before_v17_' + datetime.now().strftime('%Y%m%d_%H%M%S')
    )
    archive.mkdir(parents=False, exist_ok=False)
    for path in existing:
        shutil.move(str(path), str(archive / path.name))
    print(f'archived_previous_v17={archive} file_count={len(existing)}')


def main(argv=None):
    global OUTPUT_DIR, PRETRAIN_CHECKPOINT_PATH, _SKIP_PRETRAIN
    arguments = list(sys.argv[1:] if argv is None else argv)
    _SKIP_PRETRAIN = '--resume' in arguments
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
    OUTPUT_DIR = Path(arguments[output_index]).resolve()
    PRETRAIN_CHECKPOINT_PATH = OUTPUT_DIR / 'structure_pretrained_initial.pt'
    if (
        '--resume' not in arguments
        and '--help' not in arguments
        and '-h' not in arguments
    ):
        _archive_existing_training_files(OUTPUT_DIR)

    sys.argv = [sys.argv[0], *arguments]
    base_train.MultiAgentEnv = V17MultiAgentEnv
    base_train.MCSMAPPOAgent = TrainV17Agent
    base_train.collect_episode = collect_episode
    base_train.ppo_update = ppo_update
    original_parse_args = base_train.parse_args

    def parse_args_with_metadata():
        parsed = original_parse_args()
        parsed.model_version = 'v17_candidate_conditioned_hypergraph'
        parsed.graph_model = (
            'v16_semantic_top2_hypergraph_candidate_conditioned_readout'
        )
        parsed.graph_scope = 'all_10_mcs_5_fcs_300_ev_fixed_node_slots'
        parsed.graph_message_passing = (
            'v15_two_hop_signed_then_candidate_conditioned_mcs_hypermessage'
        )
        parsed.graph_layers = int(GRAPH_LAYERS)
        parsed.graph_hidden_dim = int(GRAPH_HIDDEN_DIM)
        parsed.graph_attention_heads = int(ATTENTION_HEADS)
        parsed.graph_communication_range_km = float(COMM_RANGE)
        parsed.graph_feature_schema = FEATURE_SCHEMA
        parsed.hypergraph_nodes = '10_mcs_only'
        parsed.hypergraph_count = int(LATENT_HYPEREDGE_COUNT)
        parsed.hypergraph_membership = 'v16_top2_sparse_softmax'
        parsed.hypergraph_membership_temperature = float(
            MEMBERSHIP_TEMPERATURE
        )
        parsed.hypergraph_message_readout = 'candidate_conditioned_m_i_e'
        parsed.hypergraph_candidate_relevance = (
            'other_mcs_can_reach_exact_candidate_quasi'
        )
        parsed.hypergraph_candidate_attention = (
            'learned_source_mcs_target_ev_hyperedge_attention'
        )
        parsed.hypergraph_stay_message = 'zero_no_hypergraph_context'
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
            v16_train.STRUCTURE_ALTERNATING_STEPS
        )
        parsed.structure_gradient_routing = (
            'membership_generator_aux_only;'
            'signed_encoder_candidate_hypermessage_actor_critic_ppo_only'
        )
        parsed.structure_overlap_weight = float(
            v16_train.STRUCTURE_OVERLAP_WEIGHT
        )
        parsed.structure_balance_weight = float(
            v16_train.STRUCTURE_BALANCE_WEIGHT
        )
        parsed.structure_entropy_weight = float(
            v16_train.STRUCTURE_ENTROPY_WEIGHT
        )
        parsed.structure_diversity_weight = float(
            v16_train.STRUCTURE_DIVERSITY_WEIGHT
        )
        parsed.memory_rollout_residency = 'cpu'
        parsed.memory_edge_decode = 'lossless_uint8_bit_unpack'
        parsed.memory_diagnostic_chunk_size = int(
            v16_train.DIAGNOSTIC_CHUNK_SIZE
        )
        parsed.memory_low_logical_minibatch_size = int(
            parsed.low_minibatch_size
        )
        parsed.memory_low_microbatch_size = int(
            v16_train.LOW_MICROBATCH_SIZE
        )
        parsed.memory_effective_batch_preserved = True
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
