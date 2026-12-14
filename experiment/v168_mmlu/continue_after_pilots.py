"""Continue an already queued pilot scheduler into the full evaluation."""
from shared import *
import subprocess,sys
while True:
 jobs=[read(p) for p in (BASE/'jobs').glob('pilot_*.json')]
 failed=[r for r in jobs if r.get('returncode') not in [None,0]]
 if failed:
  dump(BASE/'continuation_status.json',{'state':'pilot_failed','jobs':[r['id'] for r in failed]});sys.exit(1)
 if len(jobs)==6 and all(r.get('returncode')==0 for r in jobs):break
 if (BASE/'STOP_REQUESTED.json').exists():sys.exit(1)
 time.sleep(5)
dump(BASE/'continuation_status.json',{'state':'starting_full_run','time':time.time()})
rc=subprocess.call([PYTHON,str(Path(__file__).parent/'run.py')],cwd=ROOT)
dump(BASE/'continuation_status.json',{'state':'complete' if rc==0 else 'failed','returncode':rc,'time':time.time()})
sys.exit(rc)
