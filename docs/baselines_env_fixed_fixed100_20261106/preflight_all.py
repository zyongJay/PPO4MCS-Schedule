"""Check every requested native policy serially before launching fixed100."""
import json
from pathlib import Path
import subprocess
from common import HERE,ROOT,ENV,tasks,command,verify_preflight,write,now


def main():
    rows=[]
    for job,kind in tasks():
        output=Path(job['outputs'][kind]);report=output/'preflight.json'
        write(HERE/'preflight_status.json',dict(status='running',model=job['label'],kind=kind,updated_at=now(),completed=len(rows),total=8))
        if not report.exists():
            logfile=HERE/'preflight_logs'/f"{job['key']}_{kind}.log";logfile.parent.mkdir(exist_ok=True)
            with logfile.open('w') as stream:
                subprocess.run(command(job,kind)+['--preflight'],cwd=ROOT,env=ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
        verify_preflight(job,kind)
        rows.append(dict(key=job['key'],kind=kind,passed=True,output=str(output)))
        print('PREFLIGHT_VERIFIED '+job['key']+' '+kind,flush=True)
    write(HERE/'preflight_completed.json',dict(passed=True,completed_at=now(),checkpoints=8,results=rows))
    write(HERE/'preflight_status.json',dict(status='completed',completed_at=now(),completed=8,total=8))


if __name__=='__main__':main()
