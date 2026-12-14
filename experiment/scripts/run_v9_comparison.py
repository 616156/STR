"""Resumable six-GPU V9 supervisor."""
import argparse, concurrent.futures, fcntl, os, queue, subprocess, sys, threading, time
from experiment.src.v9_comparison import *
LOCK=threading.Lock()
def job(stage,args,gpu,tag,complete):
 if Path(complete).exists():return
 (OUT/'logs').mkdir(parents=True,exist_ok=True)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
 cmd=[sys.executable,'-m','experiment.src.v9_comparison',stage,*args];start=time.time()
 def record(event,**kw):
  with LOCK:
   with (OUT/'execution_ledger.jsonl').open('a') as f:f.write(json.dumps(dict(event=event,tag=tag,gpu=gpu,time=time.time(),command=cmd,**kw))+'\n')
 record('start');log(f'START {tag} GPU{gpu}')
 for attempt in range(1,4):
  while True:
   info=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
   free=int(info.strip())
   if free>=55000:break
   record('wait_memory',free_mib=free,attempt=attempt);time.sleep(15)
  with (OUT/'logs'/f'{tag}.log').open('a') as f:p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
  if p.returncode==0:break
  tail=(OUT/'logs'/f'{tag}.log').read_text()[-16000:]
  if 'OutOfMemoryError' not in tail:break
  record('retry_oom',attempt=attempt);time.sleep(15)
 record('end',exit_code=p.returncode,seconds=time.time()-start)
 if p.returncode or not Path(complete).exists():raise RuntimeError(f'{tag} exit={p.returncode}, completion={Path(complete).exists()}')
 log(f'DONE {tag}')
def parallel(tasks,slots=1):
 q=queue.Queue();stop=threading.Event()
 for t in tasks:q.put(t)
 def worker(gpu):
  while not stop.is_set():
   if q.empty():return
   free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
   if free<55000:
    time.sleep(15);continue
   try:t=q.get_nowait()
   except queue.Empty:return
   try:job(t[0],t[1],gpu,t[2],t[3])
   except Exception:stop.set();raise
 with concurrent.futures.ThreadPoolExecutor(max_workers=6*slots) as pool:
  futures=[pool.submit(worker,g) for _ in range(slots) for g in range(2,8)]
  for f in futures:f.result()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['all','prepare','train','test','report'],default='all');a=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  if a.phase in ['all','prepare']:
   if not (OUT/'protocol.json').exists():prepare()
   dump(OUT/'execution_status.json',dict(status='PRECHECK',time=time.time()))
   job('features',[],2,'features',OUT/'precheck.json')
   job('baseline_dev',[],3,'baseline_dev',OUT/'baseline/dev/complete.json')
  if a.phase in ['all','train']:
   verify();dump(OUT/'execution_status.json',dict(status='TRAIN_AND_DEV',time=time.time()));tasks=[]
   for seed in SEEDS:
    for m in ['E','SSV','ReFT','DiffMean','LinearProbe','PartialOR']:
     for w in WINDOWS:
      n=name(m,seed,w);tasks.append(('candidate',['--method',m,'--seed',str(seed),'--window',str(w)],n,OUT/'runs'/n/'complete.json'))
   parallel(tasks,int(os.environ.get('V9_WORKERS_PER_GPU','1')));select()
  if a.phase in ['all','test']:
   verify();assert (OUT/'operating.json').exists();dump(OUT/'execution_status.json',dict(status='TEST',time=time.time()))
   labels=['B0']+[f'{m}_{s}' for s in SEEDS for m in METHODS]
   parallel([('evaluate',['--label',x],'test_'+x,OUT/'test'/x/'scoring_complete.json') for x in labels],int(os.environ.get('V9_TEST_WORKERS_PER_GPU','1')))
   parallel([('evaluate',['--label',x],'ppl_'+x,OUT/'test'/x/'complete.json') for x in labels],1)
  if a.phase in ['all','report']:
   from experiment.scripts.report_v9_comparison import report
   report();dump(OUT/'execution_status.json',dict(status='COMPLETE',time=time.time()))
 except Exception as e:
  dump(OUT/'execution_status.json',dict(status='FAILED',time=time.time(),error=str(e)));raise
if __name__=='__main__':main()
