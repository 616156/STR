"""End-to-end generated-token throughput, including model loading; not GPU-kernel timing."""
from common import *
def main():
 result=[]
 for p in sorted((OUT/'directions').glob('curve_complete_*.json')):
  d=read(p);a=d['args'];tokens=0
  for alpha in map(float,a['alphas'].split(',')):
   tag=f'{a["tag"]}_{a["method"]}_a{str(alpha).replace(".","p")}'
   for ds in ['target_dev_fast','ordinary_dev_fast']:tokens+=sum(r['generated_tokens'] for r in rows(OUT/'generations'/tag/f'{ds}.jsonl'))
  result.append({'job':p.stem,'new_tokens':tokens,'gpu_hours':d['allocated_gpu_hours'],'tokens_per_wall_second':tokens/(3600*d['allocated_gpu_hours']),'peak_allocated_GB':d['peak_memory_gb']})
 for folder in (OUT/'generations').iterdir():
  if not folder.is_dir() or folder.name in ['T0','Ttrain']:continue
  for p in folder.glob('complete_*.json'):
   d=read(p);config=read(folder/('config_'+p.name.removeprefix('complete_')));datasets=config['datasets'].split(',');tokens=sum(r['generated_tokens'] for ds in datasets for r in rows(folder/f'{ds}.jsonl'))
   reused=folder/'reused_fast_prefix.json'
   if reused.exists():
    for rec in read(reused)['records']:
     if rec['source'].startswith('generations/') and Path(rec['destination']).stem in datasets:tokens-=sum(r['generated_tokens'] for r in rows(OUT/rec['source']))
   result.append({'job':folder.name+'/'+p.stem,'new_tokens':tokens,'gpu_hours':d['allocated_gpu_hours'],'tokens_per_wall_second':tokens/(3600*d['allocated_gpu_hours']),'peak_allocated_GB':d['peak_memory_gb']})
 dump(OUT/'performance.json',{'definition':'new generated tokens / process walltime including load; deduct exact reusedfastprefix; completed corrected generation jobs only; T0 resumed across processes so not assigned a misleading throughput','jobs':result});log({'completed_performance_jobs':len(result)})
if __name__=='__main__':main()
