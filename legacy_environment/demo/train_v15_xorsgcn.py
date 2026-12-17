"""CLI entry for the dedicated, low-only v15-xorsgcn training engine."""
from trainer_v15_xorsgcn import DEFAULT_OUTPUT_DIR, main
from collect_v15_xorsgcn import XorSGCNEnv, collect_episode


if __name__ == '__main__':
    main()
