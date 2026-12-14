"""Read-only inspection by default; explicit recovery/extra-GPU coordination never stops existing workers."""
from cap_common import *
from cap_locking import process_record,worker_records,verified_alive,config_scope
import argparse,fcntl,subprocess,sys,types,contextlib
from failure_policy import classify_failure,read_failure_window,recovery_decision,output_snapshot,validate_preserved_outputs
PYTHON='/home/hnyu/miniconda3/bin/python'
CONTROL=BASE/'resilient_control.json'

def gpu_list(text):
 values=sorted(set(int(v) for v in text.split(',') if v.strip()))
 if any(v<0 or v>7 for v in values):raise ValueError('GPU indices must be 0..7')
 return values

def job_name(j):return f"{j['model']}_{j['which']}_{j['seed']}_{j['phase']}"
def job_scope(j):return config_scope(types.SimpleNamespace(**j,benchmarks='mmlu,gsm8k,ifeval',config=None))
def job_done(j):
 return (BASE/'jobs'/f'{job_name(j)}.complete.json').exists() and all((Path(p)/'complete.json').exists() for p in job_scope(j))
def legacy_schedulers():
 found=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  r=process_record(p.name)
  if r and r['state']!='Z' and len(r['argv'])>1 and r['argv'][1]==str(CODE/'scheduler.py'):found.append(r)
 return found

def gpu_occupants():
 gpu_output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
 uuids={};memory={};owners={i:set() for i in range(8)}
 for line in gpu_output.split('\n'):
  if not line.strip():continue
  index,uid,used=[x.strip() for x in line.split(',')];uuids[uid]=int(index);memory[int(index)]=float(used)
 output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 for line in output.split('\n'):
  if not line.strip():continue
  uid,pid=[x.strip() for x in line.split(',')]
  if uid in uuids:owners[uuids[uid]].add(int(pid))
 # Reserve a worker's binding during CPU model loading before CUDA first allocates.
 for r in worker_records():owners[int(r['gpu'])].add(r['pid'])
 for index,used in memory.items():
  if used>1024 and not owners[index]:owners[index].add(-1)
 return {g:sorted(pids) for g,pids in owners.items()}

def choose(jobs,records,owners,allowed,done,reverse=False):
 occupied_scopes=set(p for r in records for p in r['scope']);free=[g for g in allowed if not owners.get(g)]
 candidates=[j for j in (list(reversed(jobs)) if reverse else jobs) if job_name(j) not in done and not occupied_scopes.intersection(job_scope(j))]
 return list(zip(free,candidates))

def configure(gpus,coexist):
 allowed=gpu_list(gpus)
 if coexist and set(allowed)&{4,5,6,7}:raise ValueError('Coexistence with original scheduler uses only explicitly released GPUs outside 4..7')
 dump(CONTROL,{'allowed_gpus':allowed,'coexist_with_original_scheduler':coexist,'configured_time':time.time(),'configured_pid':os.getpid(),'authorization':'Explicit operator --gpus argument; root must coordinate release from the other experiment before adding GPUs.'})
 return read(CONTROL)

def inspect():
 jobs=read(BASE/'job_matrix.json');rs=worker_records();done={job_name(j) for j in jobs if job_done(j)};owners=gpu_occupants()
 return {'time':time.time(),'legacy_schedulers':legacy_schedulers(),'workers':rs,'completed_jobs':len(done),'total_jobs':len(jobs),'gpu_occupants':owners,'control':read(CONTROL) if CONTROL.exists() else None}

def worker_log_identity(record):
 try:
  path=Path(os.readlink(f"/proc/{record['pid']}/fd/1"))
  if not path.is_relative_to(BASE/'logs'):return {'failure_log_path':None,'failure_log_start_offset':0}
  return {'failure_log_path':str(path),'failure_log_start_offset':path.stat().st_size}
 except (OSError,ValueError):return {'failure_log_path':None,'failure_log_start_offset':0}

def register_failure(ledger,job,worker,log_path,offset,returncode,scope,classification_override=None):
 name=job_name(job);state=ledger['jobs'].setdefault(name,{'scheduled_automatic_retries':0,'quarantined':False,'events':[]})
 body=read_failure_window(log_path,offset);kind=classification_override or classify_failure(body);event_id=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+f"_{worker.get('pid','unknown')}_{len(state['events'])+1}";directory=BASE/'automatic_recovery'/event_id;directory.mkdir(parents=True,exist_ok=True)
 (directory/'failure_window.log').write_text(body)
 try:snapshot=output_snapshot(scope);snapshot_error=None
 except Exception as error:snapshot=[];snapshot_error=repr(error);kind='output_integrity_error'
 decision=recovery_decision(kind,state['scheduled_automatic_retries'])
 event={'event_id':event_id,'time':time.time(),'job':job,'worker':worker,'log_path':log_path,'log_start_offset':offset,'returncode':returncode,'classification':kind,'decision':decision,'failure_window_sha256':sha(directory/'failure_window.log'),'outputs_before_recovery':snapshot,'snapshot_error':snapshot_error,'protocol_sha256':sha(BASE/'protocol.json'),'generation_revision_sha256':sha(BASE/'generation_revision.json'),'scientific_changes':False}
 dump(directory/'event.json',event);state['events'].append(str(directory/'event.json'));state['last_classification']=kind;state['last_failure_time']=event['time'];state['last_output_snapshot']=snapshot;state['resolved']=False
 if decision=='retry_same_frozen_job_once':state['scheduled_automatic_retries']+=1;state['quarantined']=False;state['pending_automatic_retry']=True
 else:state['quarantined']=True;state['pending_automatic_retry']=False
 state['manual_review_required']=kind!='known_sdpa_execution_error'
 dump(BASE/'automatic_recovery_ledger.json',ledger);log({'worker_failure':name,'classification':kind,'decision':decision,'event':str(directory/'event.json')})
 return event

def reconcile_previous_status(previous,ledger,jobs,records,runid):
 """Settle a recorded attempt that exited while its coordinator was absent."""
 by_name={job_name(j):j for j in jobs};by_pid={r['pid']:r for r in records};adopted={};audit=[]
 settled=set(ledger.get('settled_previous_attempts',[]))
 prior=previous.get('adopted_workers',[])+previous.get('launched_workers',[])
 for old in prior:
  a=old.get('job') or old.get('arguments',{});job={k:a[k] for k in ['model','which','seed','phase'] if k in a}
  if len(job)!=4 or job_name(job) not in by_name:continue
  path=old.get('log_path',old.get('failure_log_path'));offset=old.get('log_start_offset',old.get('failure_log_start_offset',0));pid=old['pid'];current=by_pid.get(pid)
  same=current and all(current['arguments'].get(k)==v for k,v in job.items()) and ('start_ticks' not in old or current['start_ticks']==old['start_ticks'])
  if same:
   adopted[(pid,current['start_ticks'])]={**current,'failure_log_path':path,'failure_log_start_offset':offset};audit.append({'pid':pid,'job':job,'action':'adopt_alive_preserving_original_log_offset'});continue
  scope=old.get('scope',job_scope(job));token=hashlib.sha256(json.dumps([job,pid,path,offset],sort_keys=True).encode()).hexdigest()
  if token in settled:continue
  if all((Path(p)/'complete.json').exists() for p in scope):
   audit.append({'pid':pid,'job':job,'action':'scope_completed_during_coordinator_absence'})
  else:
   existing=[]
   for event_path in ledger['jobs'].get(job_name(job),{}).get('events',[]):
    event=read(event_path)
    if event['worker'].get('pid')==pid and event.get('log_path')==path and event.get('log_start_offset',0)==offset:existing.append(event_path)
   if existing:audit.append({'pid':pid,'job':job,'action':'failure_already_recorded','events':existing})
   else:
    event=register_failure(ledger,job,old,path,offset,None,scope);audit.append({'pid':pid,'job':job,'action':'settled_disappeared_attempt','classification':event['classification'],'decision':event['decision'],'event_id':event['event_id']})
  settled.add(token)
 ledger['settled_previous_attempts']=sorted(settled);dump(BASE/'automatic_recovery_ledger.json',ledger)
 dump(BASE/'coordinator_restart_reconciliation'/f'{runid}.json',{'time':time.time(),'previous_run_id':previous.get('run_id'),'source':'previous durable coordinator status and original per-attempt log offsets','records':audit})
 return adopted

def run(args):
 lock=(BASE/'resilient_scheduler.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise RuntimeError('Another resilient coordinator owns the scheduling lock; inspect or set-gpus instead')
 legacy=legacy_schedulers()
 if legacy and not args.coexist:raise RuntimeError('Original scheduler is still alive; recovery launch refused. Use inspect, or --coexist only for explicitly released extra GPUs.')
 configure(args.gpus,args.coexist);jobs=read(BASE/'job_matrix.json');by_name={job_name(j):j for j in jobs};runid=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+f'_{os.getpid()}';children={};adopted={};started=time.time();ledger_path=BASE/'automatic_recovery_ledger.json'
 previous=read(BASE/'resilient_scheduler_status.json') if (BASE/'resilient_scheduler_status.json').exists() else {}
 ledger=read(ledger_path) if ledger_path.exists() else {'policy':'one persistent automatic retry per job only for explicit known SDPA execute failure; isolate all other/continued failures and continue independent jobs','max_automatic_retries_per_job':1,'jobs':{}}
 dump(ledger_path,ledger)
 dump(BASE/'recovery_runs'/f'{runid}.json',{'run_id':runid,'started':started,'args':vars(args),'matrix_sha256':sha(BASE/'job_matrix.json'),'protocol_sha256':sha(BASE/'protocol.json'),'generation_revision_sha256':sha(BASE/'generation_revision.json'),'scheduler_source_sha256':sha(CODE/'resilient_scheduler.py'),'failure_policy_sha256':sha(CODE/'failure_policy.py'),'automatic_recovery_policy':ledger['policy']})
 adopted=reconcile_previous_status(previous,ledger,jobs,worker_records(),runid)
 while True:
  config=read(CONTROL);legacy=legacy_schedulers();allowed=config['allowed_gpus'];coexist=config['coexist_with_original_scheduler']
  if legacy and (not coexist or set(allowed)&{4,5,6,7}):raise RuntimeError('Unsafe overlap with original scheduler; no workers stopped')
  records=worker_records();record_map={(r['pid'],r['start_ticks']):r for r in records};done={job_name(j) for j in jobs if job_done(j)}
  for pid,item in list(children.items()):
   code=item['process'].poll()
   if code is None:continue
   item['log_handle'].close();del children[pid]
   if code==0 and job_done(item['job']):done.add(job_name(item['job']))
   if code!=0 or not job_done(item['job']):
    register_failure(ledger,item['job'],{'pid':pid,'gpu':item['gpu'],'kind':'launched_worker'},item['log_path'],item['log_start_offset'],code,job_scope(item['job']))
  for key,r in list(adopted.items()):
   if key in record_map and verified_alive(r):continue
   del adopted[key]
   if not all((Path(p)/'complete.json').exists() for p in r['scope']):
    a=r['arguments'];job={k:a[k] for k in ['model','which','seed','phase']}
    if job_name(job) not in by_name:
     affected=[j for j in jobs if set(job_scope(j)).intersection(r['scope'])]
     for j in affected:register_failure(ledger,j,r,r.get('failure_log_path'),r.get('failure_log_start_offset',0),None,job_scope(j),'unrecognized_adopted_scope')
     if not affected:dump(BASE/'unmanaged_worker_attention.json',{'time':time.time(),'worker':r,'note':'Unrecognized failed scope has no matrix overlap; other independent jobs continue'})
    else:register_failure(ledger,job,r,r.get('failure_log_path'),r.get('failure_log_start_offset',0),None,r['scope'])
  for r in records:
   key=(r['pid'],r['start_ticks'])
   if r['pid'] not in children and key not in adopted:adopted[key]={**r,**worker_log_identity(r)}
  for name,state in ledger['jobs'].items():
   if name not in done or state.get('resolved') or state.get('integrity_attention') or state.get('manual_review_required'):continue
   try:
    checks=[]
    for event_path in state['events']:
     checks.extend({'failure_event':event_path,**c} for c in validate_preserved_outputs(read(event_path)['outputs_before_recovery']))
    valid=all(c['prefix_or_completed_hash_preserved'] for c in checks)
   except Exception as error:checks=[{'error':repr(error)}];valid=False
   state.update(resolved=valid,quarantined=not valid,pending_automatic_retry=False,integrity_attention=not valid,completion_integrity_checks=checks,resolved_time=time.time() if valid else None);dump(ledger_path,ledger)
  quarantine={name for name,state in ledger['jobs'].items() if state.get('quarantined')};owners=gpu_occupants()
  for gpu,job in choose(jobs,records,owners,allowed,done|quarantine,reverse=bool(legacy)):
   fresh=worker_records()
   if any(set(job_scope(job)).intersection(r['scope']) for r in fresh):continue
   if gpu_occupants().get(gpu):continue
   cmd=[PYTHON,str(CODE/'runner.py'),'--model',job['model'],'--which',job['which'],'--seed',str(job['seed']),'--phase',job['phase']]
   path=BASE/'logs'/f'{job_name(job)}.recovery.{runid}.log';offset=path.stat().st_size if path.exists() else 0;f=path.open('a');env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1'};proc=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);children[proc.pid]={'process':proc,'job':job,'gpu':gpu,'log_handle':f,'log_path':str(path),'log_start_offset':offset};state=ledger['jobs'].get(job_name(job))
   if state and state.get('pending_automatic_retry'):state['pending_automatic_retry']=False;state['automatic_retry_pid']=proc.pid;state['automatic_retry_started']=time.time();dump(ledger_path,ledger)
   log({'launched':job,'gpu':gpu,'pid':proc.pid})
  current_failures=[{'job_name':name,'classification':ledger['jobs'][name]['last_classification'],'integrity_attention':ledger['jobs'][name].get('integrity_attention',False)} for name in sorted(quarantine)]
  status={'run_id':runid,'started':started,'time':time.time(),'allowed_gpus':allowed,'coexist':coexist,'complete_jobs':len(done),'total_jobs':len(jobs),'adopted_workers':list(adopted.values()),'launched_workers':[{'pid':pid,**{k:v for k,v in item.items() if k not in ['process','log_handle']}} for pid,item in children.items()],'failures':current_failures,'quarantined_jobs':sorted(quarantine),'historical_failure_event_count':sum(len(s['events']) for s in ledger['jobs'].values()),'scheduled_automatic_retries':sum(s['scheduled_automatic_retries'] for s in ledger['jobs'].values()),'gpu_occupants':owners,'automatic_recovery_ledger':str(ledger_path)}
  dump(BASE/'resilient_scheduler_status.json',status)
  if current_failures:dump(BASE/'recovery_attention.json',status)
  if len(done)==len(jobs) and not quarantine:
   dump(BASE/'scheduler_complete.json',{'jobs':len(jobs),'failures':[],'time':time.time(),'coordinator':runid,'historical_failure_event_count':status['historical_failure_event_count'],'automatic_recovery_ledger':str(ledger_path)});log('All jobs and full benchmark markers complete');return
  if quarantine and not children and not adopted:dump(BASE/'queue_drained_pending_attention.json',status)
  time.sleep(15)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['inspect','run','set-gpus'],nargs='?',default='inspect');p.add_argument('--gpus',default='4,5,6,7');p.add_argument('--coexist',action='store_true');a=p.parse_args()
 if a.action=='inspect':print(json.dumps(inspect(),ensure_ascii=False,indent=2))
 elif a.action=='set-gpus':print(json.dumps(configure(a.gpus,a.coexist),ensure_ascii=False,indent=2))
 else:run(a)
