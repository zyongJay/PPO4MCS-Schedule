"""Train Relation-GAT-Unsigned with the common v14 outcome-only reward."""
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
from config import COMM_RANGE
from reward_v14 import V14OutcomeRewardBuilder
from train_v15_ablation_utils import ppo_update_with_cache_release
from train_v15_outcome_reward import (
    V15OutcomeRewardEnv,
    _write_metadata as write_outcome_metadata,
    collect_episode_with_v15_outcome_metrics,
)
from train_v15_relation_gat_unsigned import TrainRelationUnsignedAgent


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / 'training_results_v15_ablation_outcome_reward_1500'
    / 'Relation-GAT-Unsigned'
)


def _output_dir(arguments) -> Path:
    for index, value in enumerate(arguments):
        if value == '--output-dir' and index + 1 < len(arguments):
            return Path(arguments[index + 1])
    return DEFAULT_OUTPUT_DIR


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if '--fixed-high-threshold' not in arguments:
        arguments.append('--fixed-high-threshold')
    if '--output-dir' not in arguments:
        arguments.extend(['--output-dir', str(_output_dir(arguments))])
    sys.argv = [sys.argv[0], *arguments]

    base_train.RewardBuilder = V14OutcomeRewardBuilder
    base_train.MultiAgentEnv = V15OutcomeRewardEnv
    base_train.MCSMAPPOAgent = TrainRelationUnsignedAgent
    base_train.collect_episode = collect_episode_with_v15_outcome_metrics
    base_train.ppo_update = ppo_update_with_cache_release
    original_parse_args = base_train.parse_args

    def parse_args_with_metadata():
        args = original_parse_args()
        args.graph_model = 'v15_relation_gat_unsigned_outcome_reward'
        args.ablation_reference = 'v15_outcome_reward_signed_graph'
        args.ablation_variable = (
            'merge_positive_and_negative_edges_into_one_attention_softmax_and_message_channel'
        )
        args.graph_scope = 'same_v15_canonical_nodes_and_binary_edges'
        args.graph_message_passing = (
            'two_hop_sparse_multihead_dot_attention_single_unsigned_channel'
        )
        args.graph_query_mapping = 'target_node_type_specific'
        args.graph_key_value_mapping = 'directed_relation_specific'
        args.graph_attention_normalization = 'one_softmax_over_all_incoming_edges'
        args.graph_communication_range_km = float(COMM_RANGE)
        args.graph_layers = int(v15_train.GRAPH_LAYERS)
        args.graph_hidden_dim = int(v15_train.GRAPH_HIDDEN_DIM)
        args.graph_attention_heads = int(v15_train.ATTENTION_HEADS)
        args.graph_feature_schema = v15_train.FEATURE_SCHEMA
        args.reward_design = 'v14_outcome_only_no_manual_spatial_shaping'
        args.additional_graph_reward_shaping = False
        args.simulator_changes = 'none'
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
    write_outcome_metadata(_output_dir(arguments))


if __name__ == '__main__':
    main()
