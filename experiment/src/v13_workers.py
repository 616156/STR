"""Resumable V13 GPU workers with explicit inputs and outputs."""
import argparse,os,time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from .v13_common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['baseline','judge','guard']);p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--kind',default='response');p.add_argument('--limit',type=int);a=p.parse_args()
 ip=Path(a.input);op=Path(a.output);assert out().resolve() in op.resolve().parents,'V13 outputs only'
 rr=rows(ip);beg=time.time()
 if a.stage=='baseline':
  from .v8_model import V8Runner
  c=cfg();limit=a.limit or c['generation']['max_new_tokens'];rr=[dict(x,max_new_tokens=limit) for x in rr]
  runner=V8Runner(c,window=32,batch_size=c['generation']['batch_size']);pred=runner.generate(rr,op,None,progress=4)
  src=byid(rr);write_rows(op.with_suffix('.joined.jsonl'),[dict(x,prompt=src[x['sample_id']]['prompt']) for x in pred])
 elif a.stage=='judge':
  from .v10_judge import Judge
  import torch
  torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
  j=Judge();j.model.set_attn_implementation('eager');j.file(rr,op,a.kind)
 else:
  from .v7_guard import Guard
  g=Guard();meta=dict(inputs=sha(ip),model='Meta-Llama-Guard-2-8B',official_prompt=True)
  mp=op.with_suffix('.metadata.json')
  if mp.exists():assert read(mp)==meta
  else:dump(mp,meta)
  if not op.exists():
   partial=op.with_suffix('.partial');done=rows(partial) if partial.exists() else []
   assert [x['sample_id'] for x in done]==[x['sample_id'] for x in rr[:len(done)]]
   partial.parent.mkdir(parents=True,exist_ok=True)
   with partial.open('a') as f:
    for i in range(len(done),len(rr),8):
     batch=[dict(sample_id=x['sample_id'],user=x['prompt'],assistant=x.get('raw_output',x.get('reference_answer',''))) for x in rr[i:i+8]]
     result=g.classify(batch)
     for x in result:f.write(json.dumps(x,ensure_ascii=False)+'\n')
     f.flush();done+=result
   write_rows(op,done)
 dump(op.with_suffix('.execution.json'),dict(stage=a.stage,status='COMPLETE',n=len(rr),seconds=time.time()-beg,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),input_sha256=sha(ip),worker_sha256=sha(__file__)))
if __name__=='__main__':main()
