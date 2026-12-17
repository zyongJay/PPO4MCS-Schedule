"""Train the homogeneous, relation/sign-agnostic GCN v15 baseline."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault(
    'PYTORCH_CUDA_ALLOC_CONF',
    'expandable_segments:True,garbage_collection_threshold:0.8',
)

import train as base_train
import train_v15 as v15_train
from config import COMM_RANGE, MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from global_gcn_v15 import HomogeneousGCNMAPPOAgent
from observation_v15 import FEATURE_SCHEMA, V15_LAYOUT
from train_v15_ablation_utils import ppo_update_with_cache_release


GRAPH_HIDDEN_DIM = v15_train.GRAPH_HIDDEN_DIM
GRAPH_LAYERS = v15_train.GRAPH_LAYERS
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / 'training_results_v15_ablation' / 'GCN'
)


class TrainGCNAgent(HomogeneousGCNMAPPOAgent):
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
            low_actor_lr=(low_actor_lr or 3e-4),
            low_critic_lr=(low_critic_lr or 5e-4),
            recharge_threshold_kwh=float(MCS_RECHARGE_THRESHOLD),
            battery_capacity_kwh=float(MCS_BATTERY_CAPACITY),
            device=device,
        )
        self.set_graph_diagnostics_enabled(False)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if '--fixed-high-threshold' not in arguments:
        arguments.append('--fixed-high-threshold')
    if '--output-dir' not in arguments:
        arguments.extend(['--output-dir', str(DEFAULT_OUTPUT_DIR)])
    sys.argv = [sys.argv[0], *arguments]
    base_train.MultiAgentEnv = v15_train.V15MultiAgentEnv
    base_train.MCSMAPPOAgent = TrainGCNAgent
    base_train.collect_episode = v15_train.collect_episode_with_v15_metrics
    base_train.ppo_update = ppo_update_with_cache_release
    original_parse_args = base_train.parse_args

    def parse_args_with_metadata():
        args = original_parse_args()
        args.graph_model = 'v15_homogeneous_gcn_unsigned'
        args.ablation_reference = v15_train.TrainV15Agent.ARCHITECTURE
        args.ablation_variable = (
            'replace_signed_relation_aware_attention_with_homogeneous_gcn'
        )
        args.graph_scope = 'same_v15_canonical_nodes_and_binary_edges'
        args.graph_message_passing = (
            'two_hop_homogeneous_self_looped_symmetric_degree_normalized_gcn'
        )
        args.graph_edge_semantics = (
            'all_v15_positive_negative_and_relation_labels_merged_as_untyped_edges'
        )
        args.graph_attention_normalization = 'not_applicable_no_attention'
        args.graph_query_mapping = 'not_applicable_no_qkv'
        args.graph_key_value_mapping = 'not_applicable_no_qkv'
        args.graph_communication_range_km = float(COMM_RANGE)
        args.graph_layers = int(GRAPH_LAYERS)
        args.graph_hidden_dim = int(GRAPH_HIDDEN_DIM)
        args.graph_attention_heads = 0
        args.graph_feature_schema = FEATURE_SCHEMA
        args.v15_graph_state_dim = int(V15_LAYOUT.graph_dim)
        args.reward_design = 'unchanged_from_v15'
        args.simulator_changes = 'none'
        args.candidate_action_set = 'unchanged_from_v15'
        args.graph_training_diagnostics = 'disabled_after_ablation_validation'
        args.share_low_graph_snapshots = True
        args.low_self_state_shared_prefix_dim = 1
        args.cuda_allocator_config = os.environ.get(
            'PYTORCH_CUDA_ALLOC_CONF', ''
        )
        args.cuda_cache_release = 'every_10_complete_ppo_updates'
        return args

    base_train.parse_args = parse_args_with_metadata
    base_train.main()


if __name__ == '__main__':
    main()
