"""Train the homogeneous GCN baseline with the common v14 outcome reward."""
from __future__ import annotations

import json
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
from train_v15_gcn import TrainGCNAgent
from train_v15_outcome_reward import (
    V15OutcomeRewardEnv,
    _write_metadata as write_outcome_metadata,
    collect_episode_with_v15_outcome_metrics,
)


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / 'training_results_v15_ablation_outcome_reward_1500' / 'GCN'
)


def _output_dir(arguments) -> Path:
    for index, value in enumerate(arguments):
        if value == '--output-dir' and index + 1 < len(arguments):
            return Path(arguments[index + 1])
    return DEFAULT_OUTPUT_DIR


def _write_metadata(output_dir: Path) -> None:
    write_outcome_metadata(output_dir)
    path = output_dir / 'training_config.json'
    if not path.is_file():
        return
    config = json.loads(path.read_text(encoding='utf-8'))
    config.update({
        'graph_model': 'v15_homogeneous_gcn_unsigned_outcome_reward',
        'ablation_reference': 'v15_outcome_reward_signed_graph',
        'ablation_variable': (
            'replace_signed_relation_aware_attention_with_homogeneous_gcn'
        ),
        'graph_message_passing': (
            'two_hop_homogeneous_self_looped_symmetric_degree_normalized_gcn'
        ),
        'graph_edge_semantics': (
            'all_v15_positive_negative_and_relation_labels_merged_as_untyped_edges'
        ),
        'graph_attention_normalization': 'not_applicable_no_attention',
        'graph_query_mapping': 'not_applicable_no_qkv',
        'graph_key_value_mapping': 'not_applicable_no_qkv',
        'reward_experiment_change': (
            'same outcome-only reward as v15_outcome_reward; graph encoder '
            'is replaced by a homogeneous unsigned GCN'
        ),
    })
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if '--fixed-high-threshold' not in arguments:
        arguments.append('--fixed-high-threshold')
    if '--output-dir' not in arguments:
        arguments.extend(['--output-dir', str(_output_dir(arguments))])
    sys.argv = [sys.argv[0], *arguments]

    base_train.RewardBuilder = V14OutcomeRewardBuilder
    base_train.MultiAgentEnv = V15OutcomeRewardEnv
    base_train.MCSMAPPOAgent = TrainGCNAgent
    base_train.collect_episode = collect_episode_with_v15_outcome_metrics
    base_train.ppo_update = ppo_update_with_cache_release
    original_parse_args = base_train.parse_args

    def parse_args_with_metadata():
        args = original_parse_args()
        args.graph_model = 'v15_homogeneous_gcn_unsigned_outcome_reward'
        args.ablation_reference = 'v15_outcome_reward_signed_graph'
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
        args.graph_layers = int(v15_train.GRAPH_LAYERS)
        args.graph_hidden_dim = int(v15_train.GRAPH_HIDDEN_DIM)
        args.graph_attention_heads = 0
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
    _write_metadata(_output_dir(arguments))


if __name__ == '__main__':
    main()
