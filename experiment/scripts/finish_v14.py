import subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiment.src.v14_common import *
def run(args):
 log('RUN '+' '.join(args));subprocess.run([sys.executable]+args,cwd=ROOT,check=True)
while not (OUT/'fit.status.json').exists():time.sleep(15)
assert read(OUT/'fit.status.json')['complete'],read(OUT/'fit.status.json')
run(['-m','experiment.src.v14_score','prepare-dev'])
run(['experiment/scripts/run_v14_phase.py','judge-dev'])
run(['-m','experiment.src.v14_score','select'])
run(['experiment/scripts/run_v14_phase.py','test'])
run(['-m','experiment.src.v14_score','prepare-test'])
run(['experiment/scripts/run_v14_phase.py','judge-test'])
run(['experiment/scripts/finalize_v14.py'])
