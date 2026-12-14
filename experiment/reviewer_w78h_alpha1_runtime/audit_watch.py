"""CPU watcher for production failures and final independent alpha1 audit."""
import fcntl,json,os,subprocess,time
from pathlib import Path
B=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_w78h_same_source_alpha1_20261110')
CODE=Path(__file__).resolve().parent
PY='/home/hnyu/miniconda3/bin/python'
def write(path,obj):
 tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
lock=(B/'audits/.control_generation_watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
last=None;last_audit=0
print('AUDIT WATCH PID',os.getpid(),flush=True)
while True:
 state=json.loads((B/'workers/dispatch/state.json').read_text())
 helper_path=B/'workers/tail_helpers/state.json'
 helper=json.loads(helper_path.read_text()) if helper_path.exists() else {'status':'not_started'}
 targets=len(list((B/'target_evaluations').glob('*/*/test/*/complete.json')))
 safety=len(list((B/'safety_generations').glob('*/*/*/complete.json')))
 snapshot=dict(updated_unix=time.time(),pid=os.getpid(),target_complete=targets,safety_complete=safety,dispatch=state['status'],tail_helpers=helper['status'],jobs_completed=len(state['completed']),jobs_active=len(state['active']))
 write(B/'audits/control_generation_watch_status.json',snapshot)
 if state['status']=='failed' or helper['status']=='failed':
  snapshot['failure']=state.get('failed') or helper.get('failed',helper);write(B/'audits/control_generation_watch_failure.json',snapshot);print('PRODUCTION FAILURE',json.dumps(snapshot),flush=True);raise SystemExit(1)
 final=targets==120 and safety==108 and state['status']=='complete' and helper['status'] in ('complete','not_started')
 count=(targets,safety)
 if final or (count!=last and time.time()-last_audit>=120):
  command=[PY,str(CODE/'audit_alpha1.py')]+(['--deep','--require-complete'] if final else [])
  status=subprocess.run(command,env=env).returncode
  if status:
   snapshot['audit_returncode']=status;write(B/'audits/control_generation_watch_failure.json',snapshot);raise SystemExit(status)
  last=count;last_audit=time.time()
  if final:
   snapshot['status']='PASS';write(B/'audits/control_generation_watch_complete.json',snapshot);print('FINAL CONTROL/GENERATION AUDIT PASS',flush=True);break
 time.sleep(30)
