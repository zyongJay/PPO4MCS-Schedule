"""Shared training harness for the v16a/v16b/v16c stage-1 ablations."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Type

import train as base_train
import train_v15 as v15_train
from agent_v16_stage1 import Stage1AdaptiveHypergraphMAPPOAgent
from config import (
    COMM_RANGE,
    MCS_BATTERY_CAPACITY,
    MCS_RECHARGE_THRESHOLD,
)
from observation_v16 import (
    FEATURE_SCHEMA,
    ObservationBuilderV16,
    V16_CANDIDATE_DIM,
    V16_LAYOUT,
    V16_SELF_DIM,
)


GRAPH_HIDDEN_DIM = 10
GRAPH_LAYERS = 2
ATTENTION_HEADS = 2
LATENT_HYPEREDGE_COUNT = 3
MEMBERSHIP_TEMPERATURE = 0.7
HYPERGRAPH_BALANCE_WEIGHT = 1e-3
HYPERGRAPH_ENTROPY_WEIGHT = 1e-4
HYPERGRAPH_DIVERSITY_WEIGHT = 1e-4
HYPERGRAPH_OVERLAP_ALIGNMENT_WEIGHT = 1e-2


def run_stage1_training(
    version: str,
    agent_class: Type[Stage1AdaptiveHypergraphMAPPOAgent],
    *,
    overlap_alignment: bool,
    sparse_membership: bool,
    argv=None,
) -> None:
    """Run one fully isolated stage-1 version through the base trainer."""

    class TrainStage1Agent(agent_class):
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
                original_global_state_dim=int(
                    critic_state_dim - high_state_dim
                ),
                hidden_dim=hidden_dim,
                graph_hidden_dim=GRAPH_HIDDEN_DIM,
                graph_layers=GRAPH_LAYERS,
                attention_heads=ATTENTION_HEADS,
                hyperedge_count=LATENT_HYPEREDGE_COUNT,
                membership_temperature=MEMBERSHIP_TEMPERATURE,
                low_actor_lr=(low_actor_lr or 3e-4),
                low_critic_lr=(low_critic_lr or 5e-4),
                recharge_threshold_kwh=float(MCS_RECHARGE_THRESHOLD),
                battery_capacity_kwh=float(MCS_BATTERY_CAPACITY),
                device=device,
            )

    class Stage1MultiAgentEnv(v15_train.V15MultiAgentEnv):
        instances = {}

        def __init__(self, seed=42):
            super().__init__(seed)
            self.world.obs_builder = ObservationBuilderV16(self.world)

        def metrics(self):
            result = super().metrics()
            result.update({
                'stage1_version': version,
                'stage1_overlap_alignment': int(overlap_alignment),
                'stage1_sparse_membership': int(sparse_membership),
                'v16_graph_state_dim': int(V16_LAYOUT.graph_dim),
                'v16_policy_self_dim': int(V16_SELF_DIM),
                'v16_policy_candidate_dim': int(V16_CANDIDATE_DIM),
                'v16_latent_hyperedge_count': int(
                    LATENT_HYPEREDGE_COUNT
                ),
                'v16_membership_temperature': float(
                    MEMBERSHIP_TEMPERATURE
                ),
            })
            return result

    def collect_episode(agent, args, episode):
        result = v15_train._collect_episode(agent, args, episode)
        seed = int(args.seed + episode - 1)
        environment = Stage1MultiAgentEnv.instances.pop(seed)
        result[0].update(environment.metrics())
        return result

    def ppo_update(*args, **kwargs):
        agent = args[0]
        low_buffer = args[2]
        graph_parameters_before = agent.snapshot_graph_parameters()
        hypergraph_parameters_before = (
            agent.snapshot_hypergraph_parameters()
        )
        agent.reset_hypergraph_gradient_telemetry()
        agent.set_hypergraph_gradient_phase('ppo')
        metrics = v15_train._ppo_update(*args, **kwargs)
        hypergraph_parameters_after_ppo = (
            agent.snapshot_hypergraph_parameters()
        )
        metrics.update(agent.hypergraph_parameter_update_diagnostics(
            hypergraph_parameters_before, 'ppo'
        ))
        clip_ratio = float(
            kwargs.get('clip_ratio', args[6] if len(args) > 6 else 0.2)
        )
        max_grad_norm = float(
            kwargs.get('max_grad_norm', args[9] if len(args) > 9 else 0.5)
        )
        agent.set_hypergraph_gradient_phase('auxiliary')
        metrics.update(agent.hypergraph_auxiliary_update(
            low_buffer,
            balance_weight=HYPERGRAPH_BALANCE_WEIGHT,
            entropy_weight=HYPERGRAPH_ENTROPY_WEIGHT,
            diversity_weight=HYPERGRAPH_DIVERSITY_WEIGHT,
            overlap_weight=HYPERGRAPH_OVERLAP_ALIGNMENT_WEIGHT,
            max_grad_norm=max_grad_norm,
        ))
        metrics.update(agent.hypergraph_parameter_update_diagnostics(
            hypergraph_parameters_after_ppo, 'auxiliary'
        ))
        metrics.update(agent.hypergraph_parameter_update_diagnostics(
            hypergraph_parameters_before, 'total'
        ))
        metrics.update(agent.hypergraph_gradient_telemetry())
        metrics.update(agent.graph_parameter_update_diagnostics(
            graph_parameters_before
        ))
        metrics.update(agent.graph_counterfactual_diagnostics(
            low_buffer, clip_ratio
        ))
        metrics.update(agent.hypergraph_counterfactual_diagnostics(
            low_buffer
        ))
        metrics.update(agent.pop_training_diagnostics())
        return metrics

    arguments = list(sys.argv[1:] if argv is None else argv)
    if '--fixed-high-threshold' not in arguments:
        arguments.append('--fixed-high-threshold')
    if '--output-dir' not in arguments:
        arguments.extend([
            '--output-dir',
            str(
                Path(__file__).resolve().parent.parent
                / f'training_results_{version}'
            ),
        ])
    sys.argv = [sys.argv[0], *arguments]
    base_train.MultiAgentEnv = Stage1MultiAgentEnv
    base_train.MCSMAPPOAgent = TrainStage1Agent
    base_train.collect_episode = collect_episode
    base_train.ppo_update = ppo_update
    original_parse_args = base_train.parse_args

    def parse_args_with_stage1_metadata():
        args = original_parse_args()
        args.model_version = version
        args.stage1_experiment = True
        args.stage1_overlap_alignment = bool(overlap_alignment)
        args.stage1_sparse_membership = bool(sparse_membership)
        args.graph_model = (
            'v15_signed_graph_plus_stage1_adaptive_mcs_hypergraph'
        )
        args.graph_scope = 'all_10_mcs_5_fcs_300_ev_fixed_node_slots'
        args.graph_message_passing = (
            'unchanged_v15_two_hop_signed_then_unchanged_v16_mcs_hyperhop'
        )
        args.graph_layers = int(GRAPH_LAYERS)
        args.graph_hidden_dim = int(GRAPH_HIDDEN_DIM)
        args.graph_attention_heads = int(ATTENTION_HEADS)
        args.graph_communication_range_km = float(COMM_RANGE)
        args.hypergraph_nodes = '10_mcs_only'
        args.hypergraph_signed = False
        args.hypergraph_count = int(LATENT_HYPEREDGE_COUNT)
        args.hypergraph_membership = (
            'top2_sparse_softmax' if sparse_membership
            else 'dense_softmax'
        )
        args.hypergraph_membership_temperature = float(
            MEMBERSHIP_TEMPERATURE
        )
        args.hypergraph_overlap_alignment = bool(overlap_alignment)
        args.hypergraph_overlap_target = (
            'per_step_mcs_reachable_quasi_jaccard_normalized_by_scene_max'
            if overlap_alignment else 'none'
        )
        args.hypergraph_overlap_alignment_weight = float(
            HYPERGRAPH_OVERLAP_ALIGNMENT_WEIGHT
            if overlap_alignment else 0.0
        )
        args.hypergraph_balance_weight = float(
            HYPERGRAPH_BALANCE_WEIGHT
        )
        args.hypergraph_entropy_weight = float(
            HYPERGRAPH_ENTROPY_WEIGHT
        )
        args.hypergraph_diversity_weight = float(
            HYPERGRAPH_DIVERSITY_WEIGHT
        )
        args.hypergraph_actor_readout = (
            'unchanged_v16_mcs_level_message_m_i'
        )
        args.hypergraph_candidate_conditioned_readout = False
        args.graph_feature_schema = FEATURE_SCHEMA
        args.local_soft_occupancy = False
        args.local_sequential_reservation = False
        args.action_postprocessing = False
        args.additional_graph_reward_shaping = False
        args.reward_design = 'unchanged_from_v16_v15_v10_onlylow'
        args.simulator_changes = 'none'
        args.candidate_action_set = 'unchanged_v16_v15_v10_onlylow'
        args.fixed_high_threshold = True
        args.fixed_high_recharge_threshold_kwh = 40.0
        args.graph_training_diagnostics = [
            'all_v16_structure_gradient_and_counterfactual_diagnostics',
            'dynamic_candidate_overlap_target_statistics',
            'co_membership_candidate_overlap_correlation',
            'per_hyperedge_soft_mass_and_hard_fraction',
            'hyperedge_embedding_pair_cosine',
        ]
        return args

    base_train.parse_args = parse_args_with_stage1_metadata
    base_train.main()


__all__ = ['run_stage1_training']
