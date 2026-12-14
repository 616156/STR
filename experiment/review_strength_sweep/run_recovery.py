"""Durable finite task queue; roots can rebalance only via authorized gpu_pool.json."""
from prepare import *
import os,subprocess,time,signal,sys,fcntl
import tail_tasks
import recovery_integrity
PYTHON='/home/hnyu/miniconda3/bin/python'
def log(s):print(datetime.datetime.now(datetime.timezone.utc).isoformat(),s,flush=True)
def available():
 used={x.split(',')[0].strip() for x in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).splitlines() if x.strip()};pool=read(BASE/'gpu_pool.json')['gpus'];gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
 return [int(p[0]) for line in gpu.splitlines() if (p:=[z.strip() for z in line.split(',')]) and int(p[0]) in pool and p[1] not in used and int(p[2])<1024]
def start_ticks(pid):
 try:
  s=(Path("/proc")/str(pid)/"stat").read_text();return int(s[s.rfind(")")+2:].split()[19])
 except (OSError,ValueError):return None
def process_matches(pid,argv,expected_start_ticks=None):
 try:
  actual=[s.decode() for s in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0') if s]
  return actual==argv and (expected_start_ticks is None or start_ticks(pid)==expected_start_ticks)
 except (OSError,UnicodeDecodeError):return False

def artifacts_complete(job):
 if job['id'].startswith(('score_','tail_score_','sensitivity_')):return tail_tasks.strict_complete(job)
 model=job['model'];configs=read(BASE/'models.json')[model]['configs'];out=BASE/model;ident=job['id']
 if ident.startswith('generation_'):
  group=job['group'];which='T' if group=='T' else 'S';configs=[c for c in configs if c['which']==which and (which=='T' or c['seed']==int(group[1:])) and c['method'] in job['methods'].split(',')]
  return all((out/'evaluations'/split/c['control_id']/'complete.json').exists() for c in configs for split in ['dev','test'])
 if ident.startswith('sensitivity_'):
  configs=[c for c in configs if c['seed']==42 and (c['method']=='off' or c['method']=='CAA' and c['alpha'] in [2,8])]
  return all((out/'batch_sensitivity'/c['control_id']/'complete.json').exists() for c in configs)
 if ident.startswith('score_'):
  argv=job['argv'];shard=int(argv[argv.index('--shard')+1]);shards=int(argv[argv.index('--shards')+1]);configs=configs[shard::shards]
  return all((out/'scores'/split/(c['control_id']+'.complete.json')).exists() for c in configs for split in ['dev','test'])
 return False
class AdoptedProcess:
 def __init__(self,record):self.pid=record['pid'];self.record=record
 def poll(self):
  if process_matches(self.pid,self.record['argv'],self.record['start_ticks']):return None
  # Exit status is unavailable across a scheduler restart; verify durable outputs.
  self.record['completion_verification']='artifacts after adopted process exit; original exit status unavailable'
  return 0 if artifacts_complete(self.record) else 1

def ensure_single_scheduler():
 lock=(BASE/'scheduler.lock').open('a');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 # Also detect a pre-recovery-version scheduler, which did not hold this file lock.
 for entry in Path('/proc').iterdir():
  if not entry.name.isdigit() or int(entry.name)==os.getpid():continue
  try:argv=[s.decode() for s in (entry/'cmdline').read_bytes().split(b'\0') if s]
  except (OSError,UnicodeDecodeError):continue
  if argv and 'python' in argv[0] and any(x.endswith(('review_strength_sweep/run.py','review_strength_sweep/run_recovery.py')) for x in argv[1:]):raise RuntimeError(f'Another live scheduler PID {entry.name}; do not double-dispatch')
 return lock

MAX_ATTEMPTS=3
def current_attempt_log(rec):
 path=BASE/'logs'/(rec['id']+'.log')
 if not path.exists():return ''
 offset=int(rec.get('log_offset',0));size=path.stat().st_size
 with path.open('rb') as f:
  f.seek(max(offset,size-18000));return f.read().decode('utf-8',errors='replace')
def retryable_sdpa(rec):
 text=current_attempt_log(rec)
 last_trace=text.rsplit('Traceback (most recent call last):',1)[-1]
 return 'RuntimeError: Expected mha_graph.execute(' in last_trace

def normalize_failed_record(rec,reason):
 if not rec.get('attempt_history_includes_current_failure'):
  attempt={k:v for k,v in rec.items() if k not in ['attempt_history']}
  rec['attempt_history']=rec.get('attempt_history',[])+[attempt]
 rec.update(status='failed',failure_reason=reason,attempt_history_includes_current_failure=True)
 return rec

def annotate_running_identity(rec):
 assert process_matches(rec['pid'],rec['argv'],rec.get('start_ticks'))
 if 'start_ticks' not in rec:
  rec['start_ticks']=start_ticks(rec['pid']);rec['identity_migration']='exact PID/argv checked against saved recovery identities'
 if 'log_offset' not in rec:
  path=BASE/'logs'/(rec['id']+'.log');data=path.read_bytes() if path.exists() else b''
  # Pre-revision original workers had no previous attempts; the recovered wrapped
  # worker appended a unique RESOURCE_WRAPPER line after the archived failure.
  marker=data.rfind(b'RESOURCE_WRAPPER ')
  rec['log_offset']=marker if any(x.endswith('/worker_resources.py') for x in rec['argv']) and marker>=0 else 0
  rec['log_offset_migration']='last resource-wrapper startup marker, otherwise original first attempt offset0'
 return rec

def retry_job(job,rec):
 new=dict(job);new['attempt_history']=rec.get('attempt_history',[])
 # Canonical argv uses the recorded wrapper; never copy an adopted old worker.py entry.
 new['retry_source_argv']=rec['argv'];new['retry_reason']=rec.get('failure_reason')
 if rec.get('resume_integrity_manifest'):new['resume_integrity_manifest']=rec['resume_integrity_manifest']
 return new

def tail_trigger(stage,todo,active):
 return stage=='generation' and not todo and any(rec['id'].startswith('generation_') and proc.poll() is None for proc,_,rec in active.values())
def runjobs(jobs,stage):
 jobs=list(jobs)
 if stage=='generation':
  known={j['id'] for j in jobs}
  for path in (BASE/'jobs').glob('*.json'):
   old=read(path)
   if old.get('origin_stage')=='generation_tail' and old.get('status') in ['running','retry_pending','failed'] and old['id'] not in known:
    fields=['id','model','argv','config_index','origin_stage','expected_output_keys','source_hashes','review_protocol_sha256','judge_identity_sha256']
    jobs.append({k:old[k] for k in fields if k in old})
 todo=[];active={};last=0;canonical={j['id']:j for j in jobs}
 for job in jobs:
  old=BASE/'jobs'/(job['id']+'.json');quarantine=BASE/'quarantined_jobs'/(job['id']+'.json')
  if quarantine.exists():log('Retaining quarantine, not dispatching '+job['id']);continue
  if old.exists():
   record=read(old)
   if record.get('returncode')==0:
    if artifacts_complete(record):continue
    record.update(returncode=1,status='failed');normalize_failed_record(record,'returned0 but durable artifacts missing');dump(old,record);dump(quarantine,dict(job=record,reason=record['failure_reason'],time=time.time()));continue
   if record.get('status')=='running':
    if process_matches(record['pid'],record['argv'],record.get('start_ticks')):
     record=annotate_running_identity(record);assert record['gpu'] not in active,'Two live jobs claim one GPU';record['adopted_by_scheduler']=os.getpid();dump(old,record);active[record['gpu']]=(AdoptedProcess(record),None,record);log(f"Adopted live PID{record['pid']} {record['id']} on GPU{record['gpu']}");continue
    if artifacts_complete(record):
     record.update(returncode=0,status='complete',completion_verification='durable artifacts after missing process');dump(old,record);continue
    record.update(returncode=1,status='failed');normalize_failed_record(record,'process disappeared before artifacts complete');dump(old,record)
   if record.get('status') in ['failed','retry_pending']:
    record=normalize_failed_record(record,record.get('failure_reason','recorded prior failure'))
    if len(record['attempt_history'])>=MAX_ATTEMPTS or not retryable_sdpa(record):
     dump(old,record);dump(quarantine,dict(job=record,reason='nonretryable or persisted retry budget exhausted',time=time.time()));continue
    archive=BASE/'recovery'/('restart_'+str(time.time_ns()));manifest,integrity=recovery_integrity.snapshot(record,archive,BASE);record['resume_integrity_manifest']=str(manifest);dump(old,record)
    if not integrity['safe_to_resume']:
     dump(quarantine,dict(job=record,reason='invalid recovery prefix on coordinator restart',integrity=integrity,time=time.time()));continue
    job=retry_job(job,record)
  todo.append(job)
 while todo or active:
  if (BASE/'STOP_REQUESTED.json').exists():raise RuntimeError('Explicit stop requested')
  priority_path=BASE/'priority_jobs.json'
  if priority_path.exists():
   priority=read(priority_path)['job_ids'];rank={ident:i for i,ident in enumerate(priority)};todo.sort(key=lambda job:rank.get(job['id'],len(rank)))
  for gpu in available():
   if gpu in active:continue
   if not todo:
    if not tail_trigger(stage,todo,active):continue
    j=tail_tasks.candidate([r for _,_,r in active.values()])
    if j is None:continue
    canonical[j['id']]=j;log('TAIL dependency-ready '+j['id'])
   else:j=todo.pop(0)
   keys=j.setdefault('expected_output_keys',tail_tasks.output_keys(j));owned={k for _,_,r in active.values() for k in r.get('expected_output_keys',tail_tasks.output_keys(r))};assert not owned.intersection(keys),'Concurrent output ownership conflict'
   assert tail_tasks.source_hashes_unchanged(j),'Source changed before dispatch'
   logging_env=dict(CUDNN_LOGLEVEL_DBG='1',CUDNN_LOGDEST_DBG='stderr');j['runtime_logging_environment']=logging_env
   env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',**logging_env);path=BASE/'logs'/(j['id']+'.log');offset=path.stat().st_size if path.exists() else 0
   if any(x.endswith('/worker_resources.py') for x in j['argv']):assert sha(CODE/'worker_resources.py')==read(BASE/'recovery_current.json')['wrapper_sha256']
   if j.get('resume_integrity_manifest'):
    integrity=recovery_integrity.verify(j['resume_integrity_manifest'])
    if not integrity['passed']:
     dump(BASE/'quarantined_jobs'/(j['id']+'.json'),dict(job=j,reason='recovery fingerprint changed before launch',verification=integrity,time=time.time()));log('QUARANTINED fingerprint '+j['id']);continue
   f=path.open('a');proc=subprocess.Popen(j['argv'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   rec=dict(**j,gpu=gpu,pid=proc.pid,stage=j.get('origin_stage',stage),started=time.time(),status='running',start_ticks=start_ticks(proc.pid),log_offset=offset);assert rec['start_ticks'] is not None
   dump(BASE/'jobs'/(j['id']+'.json'),rec);active[gpu]=(proc,f,rec);log(f"GPU{gpu} started {j['id']}")
   if priority_path.exists():
    priority_state=read(priority_path)
    if j['id'] in priority_state['job_ids']:
     priority_state['job_ids']=[ident for ident in priority_state['job_ids'] if ident!=j['id']];priority_state.setdefault('consumed',[]).append(dict(id=j['id'],gpu=gpu,pid=proc.pid,time=time.time()));dump(priority_path,priority_state)
  for gpu,(proc,f,rec) in list(active.items()):
   rc=proc.poll()
   if rc is None:continue
   if f is not None:f.close()
   missing=rc==0 and not artifacts_complete(rec)
   if rc==0 and rec.get('resume_integrity_manifest'):
    rec['resume_integrity_verification']=recovery_integrity.verify(rec['resume_integrity_manifest']);missing=missing or not rec['resume_integrity_verification']['passed']
   if missing:rc=1
   rec.update(returncode=rc,seconds=time.time()-rec['started'],status='complete' if rc==0 else 'failed');
   if rc==0:rec['completion_validation']='all expected durable outputs verified; scoring/sensitivity include row identities, source hashes and protocol'
   del active[gpu]
   if rc:
    normalize_failed_record(rec,'returned0 but durable artifacts missing' if missing else 'worker process exited unsuccessfully')
    archive=BASE/'recovery'/('automatic_'+str(time.time_ns()));dump(archive/'job.json',rec);(archive/'failure_log_tail.txt').write_text(current_attempt_log(rec))
    resume_allowed=False
    if not missing and retryable_sdpa(rec) and len(rec['attempt_history'])<MAX_ATTEMPTS:
     manifest,integrity=recovery_integrity.snapshot(rec,archive,BASE);rec['resume_integrity_manifest']=str(manifest);resume_allowed=integrity['safe_to_resume']
    if resume_allowed:
     rec['status']='retry_pending';todo.insert(0,retry_job(canonical[rec['id']],rec));log('Same-protocol fresh-process SDPA retry '+rec['id'])
    else:
     dump(BASE/'quarantined_jobs'/(rec['id']+'.json'),dict(job=rec,reason='retry limit exhausted or non-retryable; other independent jobs continue',time=time.time()));log('QUARANTINED '+rec['id'])
   dump(BASE/'jobs'/(rec['id']+'.json'),rec);log(f"GPU{gpu} exit {rc} {rec['id']}")
  dump(BASE/'queue_status.json',dict(stage=stage,pending=len(todo),active={str(g):r for g,(_,_,r) in active.items()},time=time.time()))
  if time.time()-last>60:log(f'{stage}: pending{len(todo)}, running{len(active)}');last=time.time()
  if todo or active:time.sleep(5)
 quarantined=list((BASE/'quarantined_jobs').glob('*.json')) if (BASE/'quarantined_jobs').exists() else []
 if quarantined:raise RuntimeError('Independent queue drained; quarantined jobs require inspection: '+str(quarantined))
def freeze():
 p=BASE/'test_lock.json'
 if p.exists():return
 models=read(BASE/'models.json');bridges=[]
 for model in models:
  bs=list((BASE/model/'bridge').glob('*/*.json'));assert len(bs)==40,(model,len(bs));assert all(read(q)['passed'] for q in bs);bridges+=bs
 lock=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(BASE/'protocol.json'),configs_sha256=sha(BASE/'configs.json'),batch_plan_sha256=sha(BASE/'batch_plan.json'),matched_points_sha256=sha(BASE/'matched_points.json'),asset_manifest_sha256=sha(BASE/'asset_manifest.json'),bridge_hashes={str(q):sha(q) for q in bridges},code_hashes={str(CODE/name):sha(CODE/name) for name in ['worker.py','score_worker.py','prepare.py']},configs=read(BASE/'configs.json'));dump(p,lock)
def main():
 scheduler_lock=ensure_single_scheduler()
 (BASE/'jobs').mkdir(exist_ok=True);(BASE/'logs').mkdir(exist_ok=True)
 if not (BASE/'gpu_pool.json').exists():dump(BASE/'gpu_pool.json',dict(gpus=[0,1,2,3],authorization='root initial allocation'))
 subprocess.run([PYTHON,str(CODE/'match.py')],check=True);freeze()
 jobs=[]
 for model in read(BASE/'models.json'):
  for group in ['T','S42','S43','S44']:
   for methods in ['off,CAA','SSV','OPIUM']:
    ident=f"generation_{model}_{group}_{methods.replace(',','_')}";estimate=({'gemma3_4b':1,'llama31_8b':1.2,'gemma3_12b':2}[model])*(2 if group=='T' and methods!='off,CAA' else 1)
    jobs.append(dict(id=ident,model=model,group=group,methods=methods,estimate=estimate,argv=[PYTHON,str(CODE/'worker_resources.py'),'--model',model,'--groups',group,'--phase','full','--methods',methods]))
 jobs.sort(key=lambda x:-x['estimate']);initial=['generation_gemma3_4b_T_off_CAA','generation_llama31_8b_T_off_CAA','generation_gemma3_12b_T_SSV','generation_gemma3_12b_T_OPIUM'];jobs=[next(j for j in jobs if j['id']==ident) for ident in initial]+[j for j in jobs if j['id'] not in initial];jobs.sort(key=lambda j:0 if j['id']=='generation_llama31_8b_T_SSV' else 1);dump(BASE/'generation_jobs.json',jobs);runjobs(jobs,'generation')
 sensitivity=[dict(id='sensitivity_'+model,model=model,argv=[PYTHON,str(CODE/'worker_resources.py'),'--model',model,'--groups','T,S42','--phase','sensitivity']) for model in read(BASE/'models.json')];runjobs(sensitivity,'sensitivity_generation')
 scorejobs=[dict(id=f'score_{model}_{shard}',model=model,argv=[PYTHON,str(CODE/'score_worker.py'),'--model',model,'--shard',str(shard),'--shards','4']) for model in read(BASE/'models.json') for shard in range(4)];runjobs(scorejobs,'scoring')
 subprocess.run([PYTHON,str(CODE/'report.py')],check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'4'});dump(BASE/'queue_status.json',dict(stage='complete',time=time.time()));log('COMPLETE')
if __name__=='__main__':main()
