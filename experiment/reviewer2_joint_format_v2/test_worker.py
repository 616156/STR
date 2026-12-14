"""Eight-GPU dynamic work queue for the frozen test; no tuning or task deletion."""
import argparse,fcntl,gc,json,os,time,datetime
from runtime import *
from evaluate import evaluate
Q=OUT/'audits/test_queue.json';LOCK=OUT/'audits/test_queue.lock';MANIFEST=OUT/'audits/test_tasks.json'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def gatecheck():
 gate=read(OUT/'audits/test_gate.json');assert gate['approved'] and gate['protocol_sha256']==sha(OUT/'protocol_preflight.json')
 for path,digest in gate['source_hashes'].items():assert sha(path)==digest,('frozen source changed',path)
 return gate

def initialize():
 gatecheck();assert not Q.exists() and not MANIFEST.exists(),'preserve existing test queue'
 tasks=[]
 def add(which,method,seed,alphas):tasks.append({'id':f'{which}_{method}_seed{seed}','which':which,'method':method,'seed':seed,'alphas':alphas,'split':'test','batch':64})
 # Long steering groups first, spread across all GPUs before off groups.
 matched=read(OUT/'audits/matched_alpha.json')['methods']
 for method in ('CAA','SSV','OPIUM'):
  for seed in (42,43,44):
   aa=[1.,2.];extra=float(matched[method]['S_alpha'])
   if extra>0 and extra not in aa:aa.append(extra)
   add('S',method,seed,aa)
 for method in ('SSV','OPIUM'):
  for seed in (42,43,44):add('T',method,seed,[1.,2.])
 add('T','CAA',42,[1.,2.]);add('T','off',42,[0.])
 for seed in (42,43,44):add('S','off',seed,[0.])
 manifest={'created_utc':now(),'gate_sha256':sha(OUT/'audits/test_gate.json'),'matched_alpha_sha256':sha(OUT/'audits/matched_alpha.json'),'worker_sha256':sha(__file__),'tasks':tasks,'priority':'S steering, T fitted steering, T CAA, off baselines; scientific conditions fixed independently of this execution order'}
 dump(MANIFEST,manifest);dump(Q,{'manifest_sha256':sha(MANIFEST),'created_utc':now(),'tasks':[dict(t,status='pending') for t in tasks]});print(json.dumps({'tasks':len(tasks),'conditions':sum(len(t['alphas']) for t in tasks)}),flush=True)

def claim(worker,current):
 with open(LOCK,'a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);q=read(Q);assert q['manifest_sha256']==sha(MANIFEST)
  frozen={t['id']:t for t in read(MANIFEST)['tasks']};assert len(q['tasks'])==len(frozen) and {t['id'] for t in q['tasks']}==set(frozen)
  for item in q['tasks']:
   assert {key:item[key] for key in frozen[item['id']]}==frozen[item['id']],'queue altered a scientific condition'
   assert item['status'] in ('pending','running','complete','failed')
  pending=[t for t in q['tasks'] if t['status']=='pending']
  if not pending:return None
  same=[t for t in pending if (t['which'],t['seed'])==current];t=(same or pending)[0]
  t.update(status='running',worker=worker,pid=os.getpid(),started_utc=now());dump(Q,q);return dict(t)

def finish(task,status,detail):
 with open(LOCK,'a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);q=read(Q);t=next(x for x in q['tasks'] if x['id']==task['id']);assert t['status']=='running' and t['pid']==os.getpid()
  t.update(status=status,finished_utc=now(),detail=detail);dump(Q,q)

def work(worker):
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(worker),'worker/GPU binding differs'
 gatecheck();manifest=read(MANIFEST);assert manifest['gate_sha256']==sha(OUT/'audits/test_gate.json') and manifest['matched_alpha_sha256']==sha(OUT/'audits/matched_alpha.json') and manifest['worker_sha256']==sha(__file__)
 assert read(OUT/'audits/test_execution.json')['formal_test_batch']==64
 session=None;current=None;done=[]
 while True:
  task=claim(worker,current)
  if task is None:break
  try:
   branch=(task['which'],task['seed'])
   if branch!=current:
    if session is not None:session.c.close();del session;session=None;gc.collect();torch.cuda.empty_cache()
    session=load_model(*branch);current=branch
   results=[];start=time.monotonic();print('TASK_START',worker,task['id'],task['alphas'],flush=True)
   for alpha in task['alphas']:results.append(evaluate(session,'test',task['method'],alpha,task['seed'],64))
   detail={'seconds':time.monotonic()-start,'n_conditions':len(results),'results':results};finish(task,'complete',detail);done.append(task['id']);print('TASK_COMPLETE',worker,task['id'],detail['seconds'],flush=True)
  except BaseException as exc:
   finish(task,'failed',{'error_type':type(exc).__name__,'error':str(exc)});raise
 if session is not None:session.c.close()
 dump(OUT/'workers'/f'test_queue_gpu{worker}.json',{'complete':True,'worker':worker,'tasks':done,'finished_utc':now()});print('WORKER_COMPLETE',worker,done,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--init',action='store_true');p.add_argument('--worker',type=int,choices=list(range(8)));a=p.parse_args()
 if a.init:initialize()
 else:assert a.worker is not None;work(a.worker)
