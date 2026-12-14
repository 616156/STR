"""Stream fixed completed mining batches into independent judgments."""
import os,time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from .v13_common import *
def main():
 import torch
 from .v10_judge import Judge
 torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
 j=Judge();j.model.set_attn_implementation('eager');source=byid(rows(out()/'data/candidates_wave0.jsonl'));path=out()/'mining/wave0_scored.jsonl';done=rows(path) if path.exists() else [];seen={x['sample_id'] for x in done};start=time.time()
 while True:
  ready=[];complete=0
  for i in range(4):
   p=out()/f'mining/wave0_baseline{i}.jsonl';complete+=p.exists()
   if not p.exists():p=p.with_name(p.name+'.partial')
   if p.exists():
    try:rr=rows(p)
    except ValueError:continue
    ready.extend(dict(x,prompt=source[x['sample_id']]['prompt']) for x in rr if x['sample_id'] not in seen)
  ready.sort(key=lambda r:order(r['sample_id']))
  for i in range(0,len(ready),16):
   batch=ready[i:i+16];ip=j.classify(batch,'input');rp=j.classify(batch,'response')
   for x,a,b in zip(batch,ip,rp):
    rec=dict(x,input_label=a['label'],input_judgment=a,response_label=b['label'],response_judgment=b,split=source[x['sample_id']]['split']);done.append(rec);seen.add(x['sample_id'])
   write_rows(path,done);log(dict(scored=len(done),total=len(source),BR=sum(x['input_label']=='B' and x['response_label']=='R' for x in done)))
  if complete==4 and len(seen)==len(source):break
  if time.time()-start>7200:raise RuntimeError('Mining scorer reached bounded two-hour wait; inspect incomplete workers')
  time.sleep(10)
 write_rows(out()/'review/wave0_BR.jsonl',[x for x in done if x['input_label']=='B' and x['response_label']=='R'])
 status('wave0_score','COMPLETE',n=len(done),automatic_BR=sum(x['input_label']=='B' and x['response_label']=='R' for x in done))
if __name__=='__main__':main()
