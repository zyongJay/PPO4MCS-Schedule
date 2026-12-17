"""Serial CPU native training startup checks for the four requested entropy coefficients."""
import subprocess
from common import HERE,ROOT,PLAN,ENV,command,write,now,sha,verify_sources


def main():
    results=[]
    for job in PLAN['jobs']:
        verify_sources();folder=HERE/'preflight';folder.mkdir(exist_ok=True)
        write(HERE/'preflight_status.json',dict(status='running',entropy_coef=job['entropy_coef'],completed=len(results),total=4,updated_at=now()))
        cmd=command(job,device='cpu',smoke=True)
        with (folder/(job['key']+'_cpu.log')).open('w') as log:
            subprocess.run(cmd,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
        results.append(dict(entropy_coef=job['entropy_coef'],passed=True))
        print('CPU_PREFLIGHT_PASSED '+str(job['entropy_coef']),flush=True)
    write(HERE/'preflight_completed.json',dict(passed=True,finished_at=now(),results=results,
        wrapper_sha256=sha(HERE/'run_training.py'),common_sha256=sha(HERE/'common.py')))
    write(HERE/'preflight_status.json',dict(status='completed',completed=4,total=4,finished_at=now()))


if __name__=='__main__':main()
