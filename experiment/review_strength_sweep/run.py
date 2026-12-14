"""Durable finite task queue; roots can rebalance only via authorized gpu_pool.json."""
from prepare import *
import os,subprocess,time,signal,sys,fcntl
PYTHON='/home/hnyu/miniconda3/bin/python'
def log(s):print(datetime.datetime.now(datetime.timezone.utc).isoformat(),s,flush=True)
def available():
 used={x.split(',')[0].strip() for x in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).splitlines() if x.strip()};pool=read(BASE/'gpu_pool.json')['gpus'];gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
 return [int(p[0]) for line in gpu.splitlines() if (p:=[z.strip() for z in line.split(',')]) and int(p[0]) in pool and p[1] not in used and int(p[2])<1024]
def process_matches(pid,argv):
 try:
  actual=[s.decode() for s in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0') if s]
  return actual==argv
 except (OSError,UnicodeDecodeError):return False

def artifacts_complete(job):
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
  if process_matches(self.pid,self.record['argv']):return None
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
  if argv and 'python' in argv[0] and any(x.endswith('review_strength_sweep/run.py') for x in argv[1:]):raise RuntimeError(f'Another live scheduler PID {entry.name}; do not double-dispatch')
 return lock

def runjobs(jobs,stage):
 todo=[];active={};last=0
 for job in jobs:
  old=BASE/'jobs'/(job['id']+'.json')
  if old.exists():
   record=read(old)
   if record.get('returncode')==0:continue
   if record.get('status')=='running':
    if process_matches(record['pid'],record['argv']):
     assert record['gpu'] not in active,'Two old running jobs claim one GPU';record['adopted_by_scheduler']=os.getpid();active[record['gpu']]=(AdoptedProcess(record),None,record);log(f"Adopted live PID{record['pid']} {record['id']} on GPU{record['gpu']}");continue
    if artifacts_complete(record):
     record.update(returncode=0,status='complete',completion_verification='durable artifacts verified after missing original process');dump(old,record);continue
  todo.append(job)
 while todo or active:
  if (BASE/'STOP_REQUESTED.json').exists():raise RuntimeError('Explicit stop requested')
  priority_path=BASE/'priority_jobs.json'
  if priority_path.exists():
   priority=read(priority_path)['job_ids'];rank={ident:i for i,ident in enumerate(priority)};todo.sort(key=lambda job:rank.get(job['id'],len(rank)))
  for gpu in available():
   if gpu in active or not todo:continue
   j=todo.pop(0);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4');path=BASE/'logs'/(j['id']+'.log');f=path.open('a');proc=subprocess.Popen(j['argv'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);rec=dict(**j,gpu=gpu,pid=proc.pid,stage=stage,started=time.time(),status='running');dump(BASE/'jobs'/(j['id']+'.json'),rec);active[gpu]=(proc,f,rec);log(f"GPU{gpu} started {j['id']}")
   if priority_path.exists():
    priority_state=read(priority_path)
    if j['id'] in priority_state['job_ids']:
     priority_state['job_ids']=[ident for ident in priority_state['job_ids'] if ident!=j['id']];priority_state.setdefault('consumed',[]).append(dict(id=j['id'],gpu=gpu,pid=proc.pid,time=time.time()));dump(priority_path,priority_state)
  for gpu,(proc,f,rec) in list(active.items()):
   rc=proc.poll()
   if rc is None:continue
   if f is not None:f.close()
   rec.update(returncode=rc,seconds=time.time()-rec['started'],status='complete' if rc==0 else 'failed');dump(BASE/'jobs'/(rec['id']+'.json'),rec);del active[gpu];log(f"GPU{gpu} exit {rc} {rec['id']}")
   if rc:
    dump(BASE/'attention_needed.json',dict(job=rec,reason='worker failed; successful other workers remain running',time=time.time()));raise RuntimeError('Failed '+rec['id'])
  dump(BASE/'queue_status.json',dict(stage=stage,pending=len(todo),active={str(g):r for g,(_,_,r) in active.items()},time=time.time()))
  if time.time()-last>60:log(f'{stage}: pending{len(todo)}, running{len(active)}');last=time.time()
  if todo or active:time.sleep(5)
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
    jobs.append(dict(id=ident,model=model,group=group,methods=methods,estimate=estimate,argv=[PYTHON,str(CODE/'worker.py'),'--model',model,'--groups',group,'--phase','full','--methods',methods]))
 jobs.sort(key=lambda x:-x['estimate']);initial=['generation_gemma3_4b_T_off_CAA','generation_llama31_8b_T_off_CAA','generation_gemma3_12b_T_SSV','generation_gemma3_12b_T_OPIUM'];jobs=[next(j for j in jobs if j['id']==ident) for ident in initial]+[j for j in jobs if j['id'] not in initial];dump(BASE/'generation_jobs.json',jobs);runjobs(jobs,'generation')
 sensitivity=[dict(id='sensitivity_'+model,model=model,argv=[PYTHON,str(CODE/'worker.py'),'--model',model,'--groups','T,S42','--phase','sensitivity']) for model in read(BASE/'models.json')];runjobs(sensitivity,'sensitivity_generation')
 scorejobs=[dict(id=f'score_{model}_{shard}',model=model,argv=[PYTHON,str(CODE/'score_worker.py'),'--model',model,'--shard',str(shard),'--shards','4']) for model in read(BASE/'models.json') for shard in range(4)];runjobs(scorejobs,'scoring')
 subprocess.run([PYTHON,str(CODE/'report.py')],check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'4'});dump(BASE/'queue_status.json',dict(stage='complete',time=time.time()));log('COMPLETE')
if __name__=='__main__':main()
