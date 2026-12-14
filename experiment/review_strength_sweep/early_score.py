"""Reserve GPU1 after its current generation job, score one completed alpha8 condition, return GPU."""
from prepare import *
import os,time,subprocess
GPU=1;job_id='generation_llama31_8b_T_off_CAA';models=read(BASE/'models.json');configs=models['llama31_8b']['configs'];index=next(i for i,c in enumerate(configs) if c['which']=='T' and c['method']=='CAA' and c['alpha']==8)
def pool(remove):
 p=read(BASE/'gpu_pool.json');g=set(p['gpus']);g.discard(GPU) if remove else g.add(GPU);p['gpus']=sorted(g);p['temporary_gpu1_score_reservation']=remove;dump(BASE/'gpu_pool.json',p)
def main():
 pool(True);dump(BASE/'early_score_status.json',dict(status='waiting_current_generation',gpu=GPU,job=job_id,config_index=index,config=configs[index],time=time.time()))
 try:
  while True:
   path=BASE/'jobs'/(job_id+'.json');r=read(path) if path.exists() else {}
   if r.get('returncode')==0:break
   if r.get('returncode') is not None:raise RuntimeError('Generation job failed before scoring pass')
   time.sleep(10)
  lock=read(BASE/'test_lock.json');assert all(sha(f)==h for f,h in lock['code_hashes'].items());argv=['/home/hnyu/miniconda3/bin/python',str(CODE/'score_worker.py'),'--model','llama31_8b','--shard',str(index),'--shards','100'];started=time.time();env={**os.environ,'CUDA_VISIBLE_DEVICES':str(GPU)}
  with (BASE/'logs/early_score_llama_T_CAA_a8.log').open('a') as log:
   proc=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT);dump(BASE/'early_score_status.json',dict(status='running',gpu=GPU,pid=proc.pid,argv=argv,started=started));rc=proc.wait()
  dump(BASE/'early_score_status.json',dict(status='complete' if rc==0 else 'failed',returncode=rc,gpu=GPU,seconds=time.time()-started,config=configs[index],time=time.time()));assert rc==0,'Early score failed; generation GPU will still be returned'
 finally:pool(False)
if __name__=='__main__':main()
