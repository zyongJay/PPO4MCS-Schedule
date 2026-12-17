"""Train v16c: overlap alignment + top-2 sparse membership."""
from agent_v16c import V16COverlapSparseMAPPOAgent
from train_v16_stage1 import run_stage1_training


def main(argv=None):
    run_stage1_training(
        'v16c',
        V16COverlapSparseMAPPOAgent,
        overlap_alignment=True,
        sparse_membership=True,
        argv=argv,
    )


if __name__ == '__main__':
    main()
