"""Actor-only zero-count evaluation, fixed formal test scenes4100..4199."""
from pathlib import Path
from datetime import datetime
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from experiments.baselines.nodeonly.self_feature.runtime import activated, OUTPUT, with_default
from experiments.baselines.nodeonly import evaluate as base


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    args = with_default(args, '--run-dir', OUTPUT)
    args = with_default(args, '--output-dir', OUTPUT / 'evaluations' /
                        datetime.now().astimezone().strftime('%Y%m%d_%H%M%S'))
    with activated():
        base.main(args)


if __name__ == '__main__':
    main()
