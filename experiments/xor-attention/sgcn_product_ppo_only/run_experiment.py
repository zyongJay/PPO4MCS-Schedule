"""One detached experiment: fresh GPU training then latest fixed100 evaluation."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
runtime = importlib.import_module('experiments.xor-attention.sgcn_product_ppo_only.runtime')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--eval-device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    print('STAGE training1500 from scratch', flush=True)
    subprocess.run([sys.executable, '-u', str(runtime.HERE / 'train.py'), '--device', args.device,
                    '--episodes', '1500'], cwd=ROOT, check=True)
    completed = json.loads((runtime.OUTPUT / 'completed.json').read_text())
    assert completed['episode'] == 1500
    print('STAGE evaluate latest1500 seeds4100..4199', flush=True)
    subprocess.run([sys.executable, '-u', str(runtime.HERE / 'evaluate.py'),
                    '--device', args.eval_device], cwd=ROOT, check=True)
    evaluation = runtime.OUTPUT / 'evaluations/latest_seeds4100_4199_20261029'
    result = json.loads((evaluation / 'completed.json').read_text())
    assert result['scenarios'] == 100
    (runtime.OUTPUT / 'experiment_completed.json').write_text(json.dumps(dict(
        training_episodes=1500, latest_evaluation=str(evaluation),
        scenarios=100, completed_at=result['completed_at']), indent=2))
    print('EXPERIMENT COMPLETE ' + str(runtime.OUTPUT), flush=True)


if __name__ == '__main__':
    main()
