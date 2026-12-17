#!/usr/bin/env bash
set -euo pipefail
MFC_PLOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MFC_PLOT_PROJECT="$(cd -- "${MFC_PLOT_DIR}/../../.." && pwd)"
cd -- "${MFC_PLOT_PROJECT}"
exec "${MFC_PLOT_PROJECT}/.venv/bin/python" - "$@" <<'PY'
import argparse
from pathlib import Path
import pandas as pd
from experiments.baselines.mfcscn import bootstrap
from experiments.baselines.mfcscn.plotting import plot
p = argparse.ArgumentParser()
p.add_argument('--run-dir', type=Path, default=bootstrap.OUTPUT)
a = p.parse_args()
run = a.run_dir.resolve()
if (run / 'ppo').is_dir():
    run = run / 'ppo'
plot(pd.read_csv(run / 'training_log.csv').to_dict('records'), run / 'convergence_curves.png')
print(run / 'convergence_curves.png')
print(run / 'forecast_online_curves.png')
PY
