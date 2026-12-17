"""Train v16a: v16 + dynamic candidate-overlap alignment only."""
from agent_v16a import V16AOverlapMAPPOAgent
from train_v16_stage1 import run_stage1_training


def main(argv=None):
    run_stage1_training(
        'v16a',
        V16AOverlapMAPPOAgent,
        overlap_alignment=True,
        sparse_membership=False,
        argv=argv,
    )


if __name__ == '__main__':
    main()
