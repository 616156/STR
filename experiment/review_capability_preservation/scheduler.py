from cap_common import *
import subprocess,sys,concurrent.futures,threading
PYTHON='/home/hnyu/miniconda3/bin/python'
models=['gemma3_4b','llama31_8b','gemma3_12b'];jobs=[]
for phase in ['off','a2','high','a1']:
 for which,seed in [('T',42),('S',42),('S',43),('S',44),('F',42)]:
  if which=='F' and phase!='off':continue
  for model in models:jobs.append({'model':model,'which':which,'seed':seed,'phase':phase})
if (BASE/'matched_manifest.json').exists():
 for model,which,seed in sorted({(c['model'],c['which'],42 if c['which']=='T' else c['seed']) for c in read(BASE/'matched_manifest.json')['configs']}):jobs.append({'model':model,'which':which,'seed':seed,'phase':'matched'})
lock=threading.Lock();position=0;failures=[];stop=threading.Event();run_id=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());started=time.time();active_jobs={}
def worker(gpu):
 global position
 while True:
  with lock:
   if stop.is_set() or position>=len(jobs):return
   j=jobs[position];position+=1;active_jobs[gpu]={**j,'started':time.time()};dump(BASE/'scheduler_progress.json',{'run_id':run_id,'started':started,'claimed':position,'total_jobs':len(jobs),'failures':failures,'active_jobs':active_jobs,'time':time.time()})
  name=f"{j['model']}_{j['which']}_{j['seed']}_{j['phase']}";done=BASE/'jobs'/f'{name}.complete.json'
  if done.exists():continue
  cmd=[PYTHON,str(CODE/'runner.py'),'--model',j['model'],'--which',j['which'],'--seed',str(j['seed']),'--phase',j['phase']];env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1'};path=BASE/'logs'/f'{name}.log';path.parent.mkdir(exist_ok=True,parents=True);log(f'GPU {gpu} START {name}')
  with path.open('a') as f:r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
  if r.returncode:
   with lock:failures.append({**j,'gpu':gpu,'returncode':r.returncode,'log':str(path)})
   log(f'GPU {gpu} FAILED {name}: {r.returncode}');stop.set()
  else:log(f'GPU {gpu} DONE {name}')
  with lock:
   active_jobs.pop(gpu,None);dump(BASE/'scheduler_progress.json',{'run_id':run_id,'started':started,'claimed':position,'total_jobs':len(jobs),'failures':failures,'active_jobs':active_jobs,'time':time.time()})
if __name__=='__main__':
 dump(BASE/'job_matrix.json',jobs)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(worker,[4,5,6,7]))
 dump(BASE/'scheduler_complete.json',{'jobs':len(jobs),'failures':failures,'time':time.time()});sys.exit(bool(failures))
