"""Run frozen reproduction and disjoint-data sensitivity checks on GPU2--7."""
import concurrent.futures as cf, subprocess,sys,os,queue,json
from pathlib import Path
from opium_reproduce import ROOT,OUT,CONFIGS,log,dump
pool=queue.Queue()
for gpu in range(2,8):pool.put(gpu)
def run(job):
 label,args=job;gpu=pool.get()
 try:
  log(f'START GPU{gpu} {label}')
  with (OUT/'logs'/f'{label}.log').open('a') as f:
   p=subprocess.run([sys.executable,'-u',str(ROOT/'experiment/scripts/opium_reproduce.py')]+args,cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'TOKENIZERS_PARALLELISM':'false'},stdout=f,stderr=subprocess.STDOUT)
  log(f'END GPU{gpu} {label} exit={p.returncode}')
  return dict(job=label,gpu=gpu,returncode=p.returncode)
 finally:pool.put(gpu)
def phase(name,jobs):
 with cf.ThreadPoolExecutor(max_workers=6) as ex:result=list(ex.map(run,jobs))
 dump(OUT/f'{name}.status.json',result)
 assert all(x['returncode']==0 for x in result),result
phase('upstream_training',[(n+'_upstream_train',['train','--name',n,'--track','upstream']) for n in CONFIGS])
phase('disjoint_training',[(n+'_disjoint_train',['train','--name',n,'--track','disjoint']) for n in CONFIGS])
jobs=[]
for name in CONFIGS:
 conditions=['base','vanilla','opium_upstream','opium_disjoint']
 if 'external' in name:conditions.insert(2,'directional_ablation')
 for c in conditions:jobs.append((name+'_'+c+'_full',['evaluate','--name',name,'--conditions',c]))
phase('generation',jobs)
log('All OPIUM generation jobs complete')
