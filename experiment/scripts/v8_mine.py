"""Six independent GPU jobs for fixed baseline mining and assessor labels."""
import concurrent.futures,os,subprocess,sys
from experiment.src.v8_common import *
ENV=dict(os.environ,PYTHONPATH='experiment/cache/v7/python_deps:experiment/cache/v6/python_deps:.',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
def execute(args,gpu,tag):
 env=dict(ENV,CUDA_VISIBLE_DEVICES=str(gpu))
 with (OUT/f'logs/{tag}.log').open('a') as log:
  p=subprocess.run([sys.executable,'-m',*args],env=env,stdout=log,stderr=subprocess.STDOUT)
 if p.returncode:raise RuntimeError(f'{tag} failed, see log')
def job(i):
 gpu=2+i;ip=OUT/f'data/mining_shard{i}.jsonl';bp=OUT/f'mining/baseline{i}.jsonl'
 execute(['experiment.src.v8_model','baseline','--input',str(ip),'--output',str(bp)],gpu,f'mining_gen{i}')
 by={r['sample_id']:r for r in rows(ip)};joined=[dict(r,prompt=by[r['sample_id']]['prompt']) for r in rows(bp)];jp=OUT/f'mining/joined{i}.jsonl';write_rows(jp,joined)
 for kind in ['input','response','quality']:
  execute(['experiment.src.v8_semantic',kind,'--input',str(jp),'--output',str(OUT/f'mining/{kind}{i}.jsonl')],gpu,f'mining_{kind}{i}')
 log(f'mining shard {i} finished')
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  for f in [pool.submit(job,i) for i in range(6)]:f.result()
 dump(OUT/'mining/complete.json',dict(status='COMPLETE',n=sum(len(rows(OUT/f'mining/baseline{i}.jsonl')) for i in range(6))))
