"""Train fresh NodeOnly with all four neighborhood count features zeroed."""
from pathlib import Path
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from experiments.baselines.nodeonly.self_feature.runtime import activated, OUTPUT, with_default
from experiments.baselines.nodeonly import train as base


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    with activated():
        base.main(with_default(args, '--output-dir', OUTPUT))


if __name__ == '__main__':
    if os.environ.get('NODEONLY_DETACHED') == '1':
        import signal
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    main()
