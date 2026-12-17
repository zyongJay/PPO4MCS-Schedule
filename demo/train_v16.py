"""Train v16: v15 signed graph plus adaptive latent MCS hyperedges.

The simulator, reward, fixed 40 kWh High rule, candidate actions, rollout
semantics and PPO defaults are unchanged from v15.  V16 adds three unsigned
latent MCS hyperedges after the unchanged two-hop signed graph encoder.
"""
from __future__ import annotations

import sys
from pathlib import Path

import train as base_train
import train_v15 as v15_train
from agent_v16 import V16AdaptiveHypergraphMAPPOAgent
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


class TrainV16Agent(V16AdaptiveHypergraphMAPPOAgent):
    """Constructor-compatible adapter for the unchanged base trainer."""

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
            recharge_threshold_kwh=float(MCS_RECHARGE_THRESHOLD),
            battery_capacity_kwh=float(MCS_BATTERY_CAPACITY),
            device=device,
        )


class V16MultiAgentEnv(v15_train.V15MultiAgentEnv):
    """Observation-only v16 adapter; the physical simulator is unchanged."""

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


def collect_episode_with_v16_metrics(agent, args, episode):
    result = v15_train._collect_episode(agent, args, episode)
    seed = int(args.seed + episode - 1)
    environment = V16MultiAgentEnv.instances.pop(seed)
    result[0].update(environment.metrics())
    return result


def ppo_update_with_v16_metrics(*args, **kwargs):
    agent = args[0]
    low_buffer = args[2]
    graph_parameters_before = agent.snapshot_graph_parameters()
    hypergraph_parameters_before = agent.snapshot_hypergraph_parameters()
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
    metrics.update(agent.hypergraph_counterfactual_diagnostics(low_buffer))
    metrics.update(agent.pop_training_diagnostics())
    return metrics


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if '--fixed-high-threshold' not in arguments:
        arguments.append('--fixed-high-threshold')
    if '--output-dir' not in arguments:
        arguments.extend([
            '--output-dir',
            str(
                Path(__file__).resolve().parent.parent
                / 'training_results_v16'
            ),
        ])
    sys.argv = [sys.argv[0], *arguments]
    base_train.MultiAgentEnv = V16MultiAgentEnv
    base_train.MCSMAPPOAgent = TrainV16Agent
    base_train.collect_episode = collect_episode_with_v16_metrics
    base_train.ppo_update = ppo_update_with_v16_metrics
    original_parse_args = base_train.parse_args

    def parse_args_with_v16_metadata():
        args = original_parse_args()
        args.graph_model = (
            'v15_binary_signed_graph_plus_adaptive_latent_mcs_hypergraph'
        )
        args.graph_scope = 'all_10_mcs_5_fcs_300_ev_fixed_node_slots'
        args.graph_active_ev = 'quasi_or_iev'
        args.graph_active_mcs = 'not_broken_and_not_energy_stranded'
        args.graph_edge_storage = 'lossless_bit_packed_binary_relations'
        args.graph_message_passing = (
            'two_hop_sparse_signed_attention_then_one_mcs_hypergraph_hop'
        )
        args.graph_layers = int(GRAPH_LAYERS)
        args.graph_hidden_dim = int(GRAPH_HIDDEN_DIM)
        args.graph_attention_heads = int(ATTENTION_HEADS)
        args.graph_positive_relations = ['mcs_ev', 'fcs_ev']
        args.graph_negative_relations = [
            'mcs_mcs', 'mcs_fcs', 'fcs_fcs', 'ev_ev',
        ]
        args.graph_communication_range_km = float(COMM_RANGE)
        args.graph_edge_weight = 'binary_sign_only'
        args.graph_attention_normalization = (
            'separate_softmax_for_positive_and_negative_neighbors'
        )
        args.graph_negative_message_rule = (
            'independent_competition_channel_not_numeric_subtraction'
        )
        args.hypergraph_nodes = '10_mcs_only'
        args.hypergraph_signed = False
        args.hypergraph_count = int(LATENT_HYPEREDGE_COUNT)
        args.hypergraph_membership = (
            'deterministic_diagonal_gaussian_responsibility_plus_attention'
        )
        args.hypergraph_gaussian_sampling = False
        args.hypergraph_membership_temperature = float(
            MEMBERSHIP_TEMPERATURE
        )
        args.hypergraph_query = (
            'signed_mcs_embedding_plus_attention_pooled_reachable_quasi'
        )
        args.hypergraph_aggregation = (
            'one_leave_one_out_node_hyperedge_node_attention_hop'
        )
        args.hypergraph_residual = 'sigmoid_gate_layernorm_ffn'
        args.hypergraph_actor_critic_share_parameters = False
        args.hypergraph_balance_weight = float(HYPERGRAPH_BALANCE_WEIGHT)
        args.hypergraph_entropy_weight = float(HYPERGRAPH_ENTROPY_WEIGHT)
        args.hypergraph_diversity_weight = float(HYPERGRAPH_DIVERSITY_WEIGHT)
        args.graph_global_pooling = False
        args.graph_regional_tokens = False
        args.actor_global_readout = False
        args.actor_visibility = (
            'hypergraph_augmented_own_mcs_candidate_ev_and_relation'
        )
        args.actor_legacy_manual_candidate_features = False
        args.critic_global_state = 'unchanged_v10_20_dimensional_state'
        args.graph_actor_critic_share_encoder = False
        args.graph_auxiliary_loss = True
        args.graph_training_diagnostics = [
            'all_v15_signed_graph_diagnostics',
            'membership_entropy_max_probability_and_effective_count',
            'membership_uniformity_margin_node_variation_and_hard_dominance',
            'per_hyperedge_soft_mass_and_hard_assignment_fraction',
            'gaussian_prior_attention_and_combined_assignment_logit_spreads',
            'query_and_hyperedge_embedding_pairwise_cosine',
            'hyperedge_mass_gaussian_scale_and_prototype_similarity',
            'candidate_overlap_membership_correlation',
            'hypergraph_message_gate_update_and_gradient_norms',
            'separate_ppo_and_auxiliary_hypergraph_gradient_telemetry',
            'separate_ppo_auxiliary_and_total_hypergraph_parameter_updates',
            'signed_edge_ablation_counterfactuals',
            'hypergraph_only_ablation_counterfactuals',
        ]
        args.graph_counterfactual_ablation = [
            'zero_all_signed_edges_keep_nodes_candidates_and_hypergraph',
            'disable_hypergraph_keep_full_v15_signed_graph',
        ]
        args.graph_feature_schema = FEATURE_SCHEMA
        args.local_soft_occupancy = False
        args.local_sequential_reservation = False
        args.action_postprocessing = False
        args.additional_graph_reward_shaping = False
        args.reward_design = 'unchanged_from_v15_and_v10_onlylow'
        args.simulator_changes = 'none'
        args.candidate_action_set = 'unchanged_v15_v10_onlylow'
        args.patrol_enabled = False
        return args

    base_train.parse_args = parse_args_with_v16_metadata
    base_train.main()


if __name__ == '__main__':
    main()
