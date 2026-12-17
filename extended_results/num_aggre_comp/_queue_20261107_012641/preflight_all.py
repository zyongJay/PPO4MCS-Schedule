"""Real two-episode PPO training per depth on CPU/CUDA; CPU resume to episode3."""
import json
import subprocess
from common import HERE, ROOT, PLAN, ENV, command, write, now, sha, verify_sources


def main():
    results = []
    assert json.loads((HERE/'architecture_tests.json').read_text())['passed']
    folder = HERE/'preflight'; folder.mkdir(exist_ok=True)
    for device in ('cpu', 'cuda'):
        for job in PLAN['jobs']:
            for resume in ((False, True) if device == 'cpu' else (False,)):
                verify_sources()
                stage = f"{job['key']}_{device}"+('_resume' if resume else '')
                write(HERE/'preflight_status.json', dict(status='running', stage=stage, completed=len(results), total=9, updated_at=now()))
                with (folder/(stage+'.log')).open('w') as log:
                    subprocess.run(command(job, device=device, smoke=True, resume=resume),
                                   cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
                assert json.loads((folder/(stage+'.json')).read_text())['passed']
                results.append(dict(stage=stage, passed=True))
                print('PREFLIGHT_STAGE_PASSED '+stage, flush=True)
    write(HERE/'preflight_completed.json', dict(passed=True, finished_at=now(), results=results,
          wrapper_sha256=sha(HERE/'run_training.py'), common_sha256=sha(HERE/'common.py'), source_sha256=PLAN['source_sha256']))
    write(HERE/'preflight_status.json', dict(status='completed', completed=9, total=9, finished_at=now()))


if __name__ == '__main__':
    main()
