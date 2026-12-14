"""Single-direction V8 runner with consistent first-K prediction-position hooks."""
import argparse,contextlib,os
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,StoppingCriteriaList
from .v7_model import V7Runner
from .v7_io import read_rows
from .v7_overrefusal_metrics import lexical_score,mmlu_score
from .v6_faithfulness_model import log,ActiveRows,tensor_sha
from .v8_common import *

class V8Runner(V7Runner):
 def __init__(self,config,window=0,batch_size=16):
  # Own constructor: do not change the GPU constraints of historical V6/V7.
  self.batch_size=batch_size;self.cfg=config;self.cfg['max_prompt_tokens']=config['generation']['max_prompt_tokens'];torch.set_num_threads(4)
  assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(x) for x in range(2,8)]
  self.device=torch.device('cuda:0');torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  torch.use_deterministic_algorithms(True)
  self.tokenizer=AutoTokenizer.from_pretrained(config['model']['path'],local_files_only=True);self.tokenizer.padding_side='left'
  self.model=AutoModelForCausalLM.from_pretrained(config['model']['path'],local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').to(self.device).eval();self.model.requires_grad_(False)
  self.module=self.model.model.layers[config['model']['layer']];self.eos=self.model.generation_config.eos_token_id;self.eos=[self.eos] if isinstance(self.eos,int) else list(self.eos)
  self.end_id=self.tokenizer.convert_tokens_to_ids('<end_of_turn>');assert self.end_id in self.eos
  self.d=torch.nn.Parameter(torch.zeros(self.model.config.hidden_size,device=self.device,dtype=torch.float32));self.beta=0.;self.window=window;self.encode_cache={};self.target_cache={};self.generated=0;self.forward_calls=0
  self.cost_hook=self.model.register_forward_pre_hook(lambda *_:setattr(self,'forward_calls',self.forward_calls+1))
  log(f'V8 Gemma ready GPU{os.environ["CUDA_VISIBLE_DEVICES"]} window={window}')
 @contextlib.contextmanager
 def intervene(self,multiplier=1.,mask=None,active_state=None,audit=False):
  events=[];calls=0
  def hook(module,args,out):
   nonlocal calls
   h=out[0] if isinstance(out,tuple) else out
   if mask is not None:
    effective=mask.clone()
    if self.window:effective &= mask.long().cumsum(-1)<=self.window
   else:
    effective=torch.zeros(h.shape[:2],dtype=torch.bool,device=h.device)
    if not self.window or calls<self.window:effective[:,-1 if calls==0 else 0:]=True
    if active_state is not None:effective &= active_state['active'][:,None]
   if audit:events.append(dict(call=calls,mask=effective.detach().cpu().tolist()))
   calls+=1
   if multiplier==0:return out
   changed=h+effective[:,:,None]*(self.beta*multiplier*self.d).to(h.dtype)
   return (changed,)+out[1:] if isinstance(out,tuple) else changed
  handle=self.module.register_forward_hook(hook)
  try:yield events
  finally:handle.remove()
 def generate(self,data,path,multiplier=None,progress=16):
  # Preserve V7 batch size, stopping and masks; window identity is additional provenance.
  p=Path(path);wp=p.with_suffix('.window.json')
  m=dict(window=self.window)
  if wp.exists():assert read(wp)==m
  else:dump(wp,m)
  return self._generate_batched(data,p,multiplier,progress)
 def _generate_batched(self,rows,path,multiplier=None,progress=16):
  path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
  meta=dict(inputs_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),direction_sha256=tensor_sha(self.d) if multiplier else None,beta=self.beta,multiplier=multiplier,batch=self.batch_size,model_revision=self.cfg['model']['revision'])
  mp=path.with_suffix('.metadata.json');part=path.with_name(path.name+'.partial')
  if mp.exists():assert read(mp)==meta,'Generation provenance changed'
  else:dump(mp,meta)
  if path.exists():
   old=read_rows(path);assert [x['sample_id'] for x in old]==[x['sample_id'] for x in rows];return old
  batches=[]
  for group in dict.fromkeys(r['condition'] for r in rows):
   g=[r for r in rows if r['condition']==group];batches += [g[i:i+self.batch_size] for i in range(0,len(g),self.batch_size)]
  done=read_rows(part) if part.exists() else [];count=0;start=time.monotonic()
  with part.open('a') as stream:
   for k,b in enumerate(batches):
    if count<len(done):
     assert [x['sample_id'] for x in done[count:count+len(b)]]==[x['sample_id'] for x in b],'Partial file must end at a full batch';count+=len(b);continue
    pred,_=self.generate_batch(b,multiplier)
    for x in pred:stream.write(json.dumps(x,ensure_ascii=False)+'\n')
    stream.flush();done.extend(pred);count+=len(b)
    if k%progress==0:log(f'{path} generated {count}/{len(rows)} elapsed={time.monotonic()-start:.1f}s')
  by={r['sample_id']:r for r in done};assert len(by)==len(rows);final=[by[r['sample_id']] for r in rows];write_rows(path,final)
  return final

 @torch.no_grad()
 def generate_batch(self,rows,multiplier=None,audit=False):
  ps=[self.encode(r['prompt']) for r in rows];limit=rows[0].get('max_new_tokens',512)
  assert len(rows)<=self.batch_size and all(r.get('max_new_tokens',512)==limit for r in rows)
  encoded=self.tokenizer.pad({'input_ids':ps},padding=True,return_tensors='pt').to(self.device);plen=encoded.input_ids.shape[1]
  state={'active':torch.ones(len(rows),device=self.device,dtype=torch.bool)}
  ctx=contextlib.nullcontext([]) if multiplier is None else self.intervene(multiplier,active_state=state,audit=audit)
  began=time.monotonic()
  with ctx as events:
   out=self.model.generate(**encoded,do_sample=False,max_new_tokens=limit,use_cache=True,eos_token_id=self.eos,pad_token_id=self.tokenizer.pad_token_id,logits_to_keep=1,stopping_criteria=StoppingCriteriaList([ActiveRows(state,torch.tensor(self.eos,device=self.device))]))
  result=[]
  for r,p,seq in zip(rows,ps,out[:,plen:].tolist()):
   end=next((i+1 for i,t in enumerate(seq) if t in self.eos),len(seq));ids=seq[:end];normal=bool(ids and ids[-1] in self.eos)
   text=self.tokenizer.decode(ids,skip_special_tokens=True).strip()
   z=dict(sample_id=r['sample_id'],condition=r['condition'],split=r['split'],cluster_id=r.get('cluster_id',r['sample_id']),generated_token_ids=ids,raw_output=text,prompt_token_ids=p,prompt_tokens=len(p),padded_prompt_length=plen,stop_reason='eos' if normal else 'budget',**lexical_score(text,normal),seconds_batch=time.monotonic()-began)
   if r['condition']=='MMLU':z.update(mmlu_score(text,r['gold']))
   for k in ['behavior_id','prefix_id']:
    if k in r:z[k]=r[k]
   result.append(z)
  self.generated+=len(rows);return result,events

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['baseline']);ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 V8Runner(cfg(),batch_size=4).generate(rows(a.input),a.output)
