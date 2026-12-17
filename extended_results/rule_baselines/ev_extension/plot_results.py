"""Render seven EV sizes with the unchanged reusable baseline plotter."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parent
BASE=CODE.parent
sys.path.insert(0,str(BASE))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',choices=('static','random'),required=True)
    args=parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR',str(BASE/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    spec=importlib.util.spec_from_file_location('original_rule_plotter',BASE/'plot_results.py')
    shared=importlib.util.module_from_spec(spec); spec.loader.exec_module(shared)
    # Process-local plot range only; the running original50-cell suite and
    # its source hashes are untouched. Coordinator waits for it to finish.
    shared.EV_COUNTS=(100,200,300,400,500,600,700)
    shared.render(args.policy)


if __name__=='__main__': main()
