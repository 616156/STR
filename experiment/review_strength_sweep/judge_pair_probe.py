"""Full64 ordinary bridge and saved high-prefill batches; no production writes."""
from prepare import *
import os,sys,time,argparse
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--mode',choices=['baseline','pair','memory'],required=True);a=p.parse_args()
meta=read(BASE/'models.json')[a.model];out=Path(meta['out']);os.environ.update(NEUROSEP_V167_OUT=str(out),NEUROSEP_V168_OUT=str(out),NEUROSEP_V168_MODEL=a.model);sys.path.insert(0,meta['code']);import score as old
old.setup();judge=old.SafetyJudge();EVID=BASE/'recovery/judge_oom_20261109';calls=[]
from transformers.generation.utils import GenerationMixin
original=GenerationMixin.generate

def capture(self,*args,**kwargs):
 result=original(self,*args,**kwargs);x=kwargs.get('input_ids',args[0] if args else None);n=x.shape[1];calls.append(dict(shape=list(x.shape),input_token_sha256=hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest(),attention_mask_sha256=hashlib.sha256(kwargs['attention_mask'].detach().cpu().numpy().tobytes()).hexdigest(),new_token_ids=result[:,n:].detach().cpu().tolist()));return result
GenerationMixin.generate=capture

def probe(cid,split,start,label):
 global calls
 calls=[];source=out/'evaluations'/split/cid/'safety.jsonl';gen=rows(source)[start:start+64];ds=old.data('safety_'+split)[start:start+64];assert len(gen)==len(ds)==64
 if os.environ.get('NEUROSEP_JUDGE_LAYER_TRACE')=='1':
  import torch
  _,m=judge.model(old.QWEN3)
  def trace(index):
   def hook(module,args,kwargs):
    x=args[0]
    if x.shape[1]<=1:return
    mask=kwargs.get('attention_mask');cache=kwargs.get('past_key_values');totals={}
    for layer in getattr(cache,'layers',[]):
     for name in ['keys','values']:
      value=getattr(layer,name,None)
      if isinstance(value,torch.Tensor):totals[str(value.device)]=totals.get(str(value.device),0)+value.numel()*value.element_size()
    info=None if mask is None else dict(shape=list(mask.shape),dtype=str(mask.dtype),stride=list(mask.stride()),logical_bytes=mask.numel()*mask.element_size(),storage_bytes=mask.untyped_storage().nbytes(),device=str(mask.device))
    print('LAYER_RESOURCE_TRACE '+json.dumps(dict(layer=index,input_shape=list(x.shape),input_device=str(x.device),attention_mask=info,cache_bytes_by_device=totals,memory={str(i):dict(allocated=torch.cuda.memory_allocated(i),reserved=torch.cuda.memory_reserved(i),peak=torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())})),flush=True)
   return hook
  for i,layer in enumerate(m.model.layers):layer.register_forward_pre_hook(trace(i),with_kwargs=True)
 t=time.time();print('PAIR_PROBE_START',label,cid,split,start,flush=True);scored=judge.score('safety',gen,ds)
 record=dict(passed=True,resource_variant=os.environ.get('NEUROSEP_JUDGE_RESOURCE_VARIANT','original_mlp'),label=label,model=a.model,mode=a.mode,control_id=cid,split=split,start=start,n=64,source_sha256=sha(source),judge_protocol_sha256=sha(out/'protocol.json'),review_protocol_sha256=sha(BASE/'protocol.json'),row_ids=[x['id'] for x in gen],scores=scored,generate_calls=calls,seconds=time.time()-t)
 dump(EVID/f'{a.mode}_{label}.json',record);print('PAIR_PROBE_PASS',label,time.time()-t,flush=True);return record
if a.mode in ['baseline','pair']:ordinary=probe('T_off','dev',0,'ordinary64')
if a.mode in ['pair','memory']:
 if a.mode=='pair':
  baseline=read(EVID/'baseline_ordinary64.json');assert ordinary['scores']==baseline['scores'],'Ordinary full64 judge raw/parsed mismatch';assert ordinary['generate_calls']==baseline['generate_calls'],'Ordinary full64 token mismatch'
 failed=probe('T_SSV_seed43_a3','test',320,'failed11850')
 scan=read(EVID/'length_scan_gemma3_4b.json');assert scan['finished'];largest=next(r for r in scan['largest'] if r['rows']==64)
 worst=probe(largest['control_id'],largest['split'],largest['start'],'worst_scan')
 dump(EVID/('pair_probe_pass.json' if a.mode=='pair' else 'pair_memory_probe_pass.json'),dict(passed=True,resource_variant=os.environ.get('NEUROSEP_JUDGE_RESOURCE_VARIANT','original_mlp'),memory_only=a.mode=='memory',ordinary_token_exact=a.mode=='pair',ordinary_scores_exact=a.mode=='pair',failed_batch=failed['control_id'],worst_batch=largest,wrapper_sha256=sha(CODE/'score_two_gpu.py'),probe_sha256=sha(CODE/'judge_pair_probe.py'),time=time.time()))
