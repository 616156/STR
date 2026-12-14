from cap_common import *
from cap_locking import process_record,worker_records
import psutil,time,sys

def snapshot():
 active=[];schedulers=[]
 for r in worker_records():
  a=r['arguments']
  try:started=psutil.Process(r['pid']).create_time()
  except (psutil.NoSuchProcess,psutil.AccessDenied):continue
  active.append({'pid':r['pid'],'gpu':r['gpu'],'started':started,'elapsed_seconds':time.time()-started,'model':a['model'],'which':a['which'],'seed':a['seed'],'phase':a['phase']})
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  r=process_record(p.name)
  if not r or r['state']=='Z' or len(r['argv'])<2:continue
  script=Path(r['argv'][1])
  if not script.is_absolute():
   try:script=(Path('/proc',p.name,'cwd').resolve()/script).resolve()
   except OSError:continue
  if script==CODE/'scheduler.py' or script==CODE/'resilient_scheduler.py' and 'run' in r['argv'][2:]:schedulers.append(r['pid'])
 original=read(BASE/'scheduler_progress.json') if (BASE/'scheduler_progress.json').exists() else {}
 recovery=read(BASE/'resilient_scheduler_status.json') if (BASE/'resilient_scheduler_status.json').exists() else None
 scheduler=recovery if recovery and recovery.get('time',0)>original.get('time',0) else original
 result={'run_id':scheduler.get('run_id','optimized_generation_v2_20261106T142259Z'),'started_utc':'2026-11-06T14:22:59Z','time':time.time(),'scheduler_pids':schedulers,'active_jobs':active,'complete_evaluations':len(list((BASE/'per_example').rglob('complete.json'))),'total_jobs':len(read(BASE/'job_matrix.json')),'scheduler_claimed':scheduler.get('claimed'),'failures':scheduler.get('failures',[]),'historical_pre_recovery_failures':original.get('failures',[]) if recovery else [],'generation_revision_sha256':sha(BASE/'generation_revision.json')}
 result['automatic_recovery_event_count']=scheduler.get('historical_failure_event_count',0)
 result['historical_formal_runtime_failure_event_count']=len(original.get('failures',[]))+result['automatic_recovery_event_count'] if recovery else len(original.get('failures',[]))
 result['quarantined_jobs']=scheduler.get('quarantined_jobs',[])
 result['scheduled_automatic_retries']=scheduler.get('scheduled_automatic_retries',0)
 dump(BASE/'scheduler_live_status.json',result);return result

if __name__=='__main__':
 while True:
  result=snapshot()
  if '--once' in sys.argv:print(json.dumps(result,ensure_ascii=False));break
  if not result['scheduler_pids'] and not result['active_jobs']:log('Scheduler no longer active');break
  time.sleep(30)
