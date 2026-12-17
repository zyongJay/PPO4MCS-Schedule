"""Isolated GPU acceptance plus same-input old/new Actor timing; never formal weights."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
import torch
from . import runtime, train
from xa_rollout import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a fresh temporary benchmark directory')
    train.main(['--device', 'cuda', '--output-dir', str(output / 'run'), '--episodes', '8', '--eval-count', '1'])
    agent, _ = runtime.Agent.load(output / 'run/checkpoints/latest_model.pt', 'cuda')
    reference = runtime.control.Agent(device='cuda')
    cfg = replace(train.Config(), eval_count=1)
    row, buffer, _, _ = collect(agent, cfg, 1)
    rng = np.random.default_rng(42)
    samples = buffer.batch(rng.choice(len(buffer), size=128), 'cuda')
    timing = {}
    for name, actor in (('old_distance_actor', reference.actor), ('candidate_actor', agent.actor)):
        actor.eval()
        for size in (1, 128):
            b = {key: value[:size] for key, value in samples.items()}
            with torch.no_grad():
                for _ in range(3): actor(b['states'], b['candidates'], b['context'])
                torch.cuda.synchronize(); start = time.perf_counter()
                for _ in range(12): actor(b['states'], b['candidates'], b['context'])
                torch.cuda.synchronize()
            timing[f'{name}_batch{size}_forward_ms'] = (time.perf_counter() - start) / 12 * 1000
            actor.train()
            for _ in range(2):
                actor.zero_grad(set_to_none=True)
                logits, _ = actor(b['states'], b['candidates'], b['context'])
                logits.square().mean().backward()
            torch.cuda.synchronize(); start = time.perf_counter()
            for _ in range(6):
                actor.zero_grad(set_to_none=True)
                logits, _ = actor(b['states'], b['candidates'], b['context'])
                logits.square().mean().backward()
            torch.cuda.synchronize()
            timing[f'{name}_batch{size}_forward_backward_ms'] = (time.perf_counter() - start) / 6 * 1000
    with (output / 'run/updates.csv').open() as f:
        import csv
        metrics = list(csv.DictReader(f))[-1]
    for name in ('forward_ms', 'forward_backward_ms'):
        timing[f'batch128_{name}_ratio'] = timing[f'candidate_actor_batch128_{name}'] / timing[f'old_distance_actor_batch128_{name}']
    result = dict(gpu=torch.cuda.get_device_name(), formal_weights_reused=False,
                  update=metrics, timings=timing, additional_rollout_seconds=row['rollout_seconds'])
    (output / 'benchmark.json').write_text(json.dumps(result, indent=2))
    print('BENCHMARK ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
