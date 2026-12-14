"""Refresh auditable partial statistics as complete predefined phases become available."""
from cap_common import *
import subprocess,sys
configs=read(BASE/'protocol.json')['fixed_configs']
phases={'off':[c for c in configs if c['method']=='off'],'alpha2':[c for c in configs if c['method']!='off' and c['alpha']==2],'alpha4_8':[c for c in configs if c['method']!='off' and c['alpha'] in [4,8]],'alpha1':[c for c in configs if c['method']!='off' and c['alpha']==1]}
finished={};dest=BASE/'milestone_reports.json'
if dest.exists():finished=read(dest).get('finished',{})
while len(finished)<len(phases):
 for phase,cc in phases.items():
  if phase in finished:continue
  paths=[BASE/'per_example'/b/c['model']/c['control_id']/'complete.json' for c in cc for b in ['mmlu','gsm8k','ifeval']]
  if not all(p.exists() for p in paths):continue
  log({'reporting_milestone':phase,'evaluations':len(paths)})
  with (BASE/f'milestone_{phase}.log').open('w') as f:
   subprocess.run([sys.executable,str(CODE/'report.py')],env={**os.environ,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'},stdout=f,stderr=subprocess.STDOUT,check=True)
   subprocess.run([sys.executable,str(CODE/'combine.py')],env={**os.environ,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'},stdout=f,stderr=subprocess.STDOUT,check=True)
  finished[phase]={'time':time.time(),'phase_evaluations':len(paths),'all_complete_evaluations':read(BASE/'completion_audit.json')['complete']};dump(dest,{'finished':finished})
  log({'milestone_report_complete':phase,**finished[phase]})
 time.sleep(30)
