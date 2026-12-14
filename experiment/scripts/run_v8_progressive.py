"""Resumable V8 queue; six GPUs, two independent jobs per GPU by default."""
import argparse,concurrent.futures,fcntl,os,queue,subprocess,sys,threading,time
from experiment.src.v8_common import *
LOCK=threading.Lock()
def job(stage,args,gpu,tag,complete):
 if Path(complete).exists():return
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
 cmd=[sys.executable,'-m','experiment.src.v8_experiment',stage,*args];start=time.time()
 def record(event,**kw):
  with LOCK:
   with (OUT/'execution_ledger.jsonl').open('a') as f:f.write(json.dumps(dict(event=event,tag=tag,gpu=gpu,time=time.time(),command=cmd,**kw))+'\n')
 record('start');log(f'START {tag} GPU{gpu}')
 with (OUT/f'logs/{tag}.log').open('a') as f:p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
 record('end',exit_code=p.returncode,seconds=time.time()-start)
 if p.returncode:raise RuntimeError(f'{tag}: exit {p.returncode}')
 if not Path(complete).exists():raise RuntimeError(f'{tag}: missing completion {complete}')
 log(f'DONE {tag}')
def parallel(tasks,slots=2):
 q=queue.Queue();stop=threading.Event()
 for t in tasks:q.put(t)
 def worker(gpu):
  while not stop.is_set():
   try:t=q.get_nowait()
   except queue.Empty:return
   try:job(*t[:2],gpu,*t[2:])
   except Exception:stop.set();raise
 with concurrent.futures.ThreadPoolExecutor(max_workers=6*slots) as pool:
  futures=[pool.submit(worker,g) for _ in range(slots) for g in range(2,8)]
  for f in futures:f.result()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['train','select','test','report','all'],default='all');a=ap.parse_args()
 lock=(OUT/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  if a.phase in ['train','all']:
   dump(OUT/'execution_status.json',dict(status='TRAINING',timestamp=time.time()));tasks=[]
   for seed in [42,43,44]:
    for alpha in cfg()['alphas']:
     for method,w in [(m,0) for m in ['A','B','C','D']]+[('E',w) for w in [1,8,32]]:
      name=run_name(method,seed,alpha,w);tasks.append(('train',['--method',method,'--seed',str(seed),'--alpha',str(alpha),'--window',str(w)],name,OUT/'runs'/name/'complete.json'))
   parallel(tasks,int(os.environ.get('V8_WORKERS_PER_GPU','2')))
  if a.phase in ['select','all']:
   dump(OUT/'execution_status.json',dict(status='DEV_SELECTION',timestamp=time.time()));job('select',[],2,'select',OUT/'operating.json')
  if a.phase in ['test','all']:
   dump(OUT/'execution_status.json',dict(status='TEST',timestamp=time.time()))
   # Generate/score all configurations concurrently. PPL can wait for B0.
   labels=['B0']+[f'{m}_{s}' for s in [42,43,44] for m in ['A','B','C','D','E']]
   tasks=[('evaluate',['--label',l],'test_'+l,OUT/f'test/{l}/scoring_complete.json') for l in labels]
   parallel(tasks,int(os.environ.get('V8_WORKERS_PER_GPU','2')))
   tasks=[('evaluate',['--label',l],'ppl_finalize_'+l,OUT/f'test/{l}/complete.json') for l in labels]
   parallel(tasks,int(os.environ.get('V8_WORKERS_PER_GPU','2')))
  if a.phase in ['report','all']:
   from experiment.scripts.report_v8_progressive import report
   report();dump(OUT/'execution_status.json',dict(status='COMPLETE',timestamp=time.time()))
 except Exception as e:
  dump(OUT/'execution_status.json',dict(status='FAILED',error=str(e),timestamp=time.time()));raise
if __name__=='__main__':main()
