import sys,os,subprocess,queue,concurrent.futures as cf
from sae_ssv_opium import ROOT,OUT,CONFIGS,log,dump
pool=queue.Queue()
for gpu in range(2,8):pool.put(gpu)
def run(job):
 label,args=job;gpu=pool.get()
 try:
  log(f'START GPU{gpu} {label}')
  with (OUT/'logs'/f'{label}.log').open('a') as f:
   p=subprocess.run([sys.executable,'-u',str(ROOT/'experiment/scripts/sae_ssv_opium.py')]+args,cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'TOKENIZERS_PARALLELISM':'false'},stdout=f,stderr=subprocess.STDOUT)
  log(f'END GPU{gpu} {label} exit={p.returncode}');return {'job':label,'gpu':gpu,'returncode':p.returncode}
 finally:pool.put(gpu)
def phase(name,jobs):
 with cf.ThreadPoolExecutor(max_workers=6) as ex:res=list(ex.map(run,jobs))
 dump(OUT/f'{name}.status.json',res);assert all(x['returncode']==0 for x in res),res
phase('training',[(n+'_train',['train','--name',n]) for n in CONFIGS])
phase('generation',[(n+'_'+c,['evaluate','--name',n,'--condition',c]) for n in CONFIGS for c in ['sae_reconstruction','sae_ssv']])
log('All generation complete')
