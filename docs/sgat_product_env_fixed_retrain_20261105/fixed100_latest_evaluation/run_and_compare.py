"""Run Latest1500 fixed100 first, then build the combined comparison."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import traceback
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
ROOT=Path(PLAN['root'])


def main():
    try:
        for script in ('evaluate.py','compare.py'):
            subprocess.run([str(ROOT/'.venv/bin/python'),'-B','-u',str(HERE/script)],cwd=ROOT,check=True)
        result=dict(status='completed',finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            latest_test_output=PLAN['output'],comparison_output=PLAN['comparison_output'])
    except BaseException:
        result=dict(status='failed',finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),error=traceback.format_exc())
        (HERE/'pipeline_failed.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        raise
    (HERE/'pipeline_completed.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
