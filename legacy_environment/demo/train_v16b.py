"""Train v16b: v16 + top-2 sparse membership only."""
from agent_v16b import V16BSparseMAPPOAgent
from train_v16_stage1 import run_stage1_training


def main(argv=None):
    run_stage1_training(
        'v16b',
        V16BSparseMAPPOAgent,
        overlap_alignment=False,
        sparse_membership=True,
        argv=argv,
    )


if __name__ == '__main__':
    main()
