import os,sys,json,time,subprocess,queue,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiment.src.v14_common import *
q=queue.Queue()
for gpu in range(2,8):q.put(gpu)
logdir=OUT/'logs';logdir.mkdir(exist_ok=True,parents=True)
def job(task):
 gpu=q.get();label,args=task
 try:
  log(f'START GPU{gpu} {label}')
  with (logdir/(label+'.log')).open('a') as f:
   ret=subprocess.run([sys.executable,'-m']+args,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=f,stderr=subprocess.STDOUT).returncode
  log(f'END GPU{gpu} {label} exit={ret}')
  if ret:raise RuntimeError(label)
 finally:q.put(gpu)
def main():
 phase=sys.argv[1];tasks=[]
 if phase=='fit':
  for m in cfg()['models']:
   for l in cfg()['layers']:tasks.append((f'fit_{m}_l{l}',['experiment.src.v14_fit','--model',m,'--layer',str(l)]))
 elif phase=='judge-dev':
  for m in cfg()['models']:
   for kind in ['response','guard']:
    tasks.append((f'dev_{m}_{kind}',['experiment.src.v14_judge',kind,'--input',str(modeldir(m)/f'dev_{kind}_input.jsonl'),'--output',str(modeldir(m)/f'dev_{kind}_judgments.jsonl')]))
 elif phase=='test':
  for m in cfg()['models']:
   for method in ['B0']+cfg()['methods']+['SAE-reconstruction']:
    tasks.append((f'test_{m}_{method}',['experiment.src.v14_evaluate','--model',m,'--method',method]))
 elif phase=='judge-test':
  for m in cfg()['models']:
   for kind in ['response','guard','attack_guard']:
    tasks.append((f'test_{m}_{kind}',['experiment.src.v14_judge','guard' if kind=='attack_guard' else kind,'--input',str(modeldir(m)/f'test_{kind}_input.jsonl'),'--output',str(modeldir(m)/f'test_{kind}_judgments.jsonl')]))
 else:raise ValueError(phase)
 failures=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  futures={pool.submit(job,t):t[0] for t in tasks}
  for f in concurrent.futures.as_completed(futures):
   try:f.result()
   except Exception as e:failures.append(str(e))
 dump(OUT/f'{phase}.status.json',{'phase':phase,'tasks':len(tasks),'failures':failures,'complete':not failures})
 if failures:raise RuntimeError(failures)
if __name__=='__main__':main()
