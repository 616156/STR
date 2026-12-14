"""Resource-only wrapper: frozen judging, unchanged batches and full input text."""
import os,sys,runpy,gc,json,time,hashlib
from pathlib import Path
os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True'
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/review_20261106/strength_sweep')
CODE=Path(__file__).resolve().parent

def install():
 import torch
 from transformers.generation.utils import GenerationMixin
 original=GenerationMixin.generate
 def state():
  free,total=torch.cuda.mem_get_info()
  return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),free=free,total=total,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
 def wrapped(self,*args,**kwargs):
  assert kwargs.get('past_key_values') is None,'Judge wrapper only supports whole fresh generation'
  before=state();gc.collect();torch.cuda.empty_cache();after=state();torch.cuda.reset_peak_memory_stats()
  x=kwargs.get('input_ids',args[0] if args else None)
  print('JUDGE_RESOURCE_BEGIN '+json.dumps(dict(time=time.time(),pid=os.getpid(),shape=list(x.shape) if x is not None else None,before=before,after=after)),flush=True)
  try:return original(self,*args,**kwargs)
  finally:print('JUDGE_RESOURCE_END '+json.dumps(dict(time=time.time(),pid=os.getpid(),state=state())),flush=True)
 GenerationMixin.generate=wrapped
 print('JUDGE_RESOURCE_WRAPPER '+json.dumps(dict(time=time.time(),pid=os.getpid(),allocator=os.environ['PYTORCH_ALLOC_CONF'],torch=torch.__version__,wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),flush=True)

def main():
 entry='score_worker.py'
 if len(sys.argv)>2 and sys.argv[1]=='--entry':entry=sys.argv[2];del sys.argv[1:3]
 assert entry in ['score_worker.py','sensitivity_score.py','judge_oom_probe.py']
 if entry=='score_worker.py':
  lock=json.loads((BASE/'test_lock.json').read_text());assert hashlib.sha256((CODE/entry).read_bytes()).hexdigest()==lock['code_hashes'][str(CODE/entry)]
 install();sys.argv[0]=str(CODE/entry);runpy.run_path(str(CODE/entry),run_name='__main__')
if __name__=='__main__':main()
