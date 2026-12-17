"""Train the optimized 32->104->64 GCN; retain old checkpoint compatibility."""
from pathlib import Path

# Import the engine first: allocator settings must precede torch initialization.
from trainer_v15_xorsgcn import TrainingModelSpec, main as train_main
from agent_v15_gcn_fresh import AGGREGATION_CONFIG_32, FreshGCNAgent


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / 'training_results_v15_gcn'
MODEL_SPEC = TrainingModelSpec('v15-gcn-fresh', FreshGCNAgent, DEFAULT_OUTPUT_DIR,
    'unsigned_single_channel_gcn_metric_success', AGGREGATION_CONFIG_32,
    configurable_gcn_profile=True)


def main(argv=None):
    return train_main(argv, model_spec=MODEL_SPEC)


if __name__ == '__main__':
    main()
