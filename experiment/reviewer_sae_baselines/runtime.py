"""Small SAE-baseline run; historical model/tokenization/MCQ code stays read-only."""
from pathlib import Path
import os,sys,json,hashlib,random,contextlib,time
import torch
ROOT=Path('/home/hnyu/NeuroSep')
BASE=ROOT/'experiment/outputs/reviewer_sae_baselines_20261111'
HIST=ROOT/'experiment/outputs/review_20261106/strength_sweep'
def read(p): return json.loads(Path(p).read_text())
def rows(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in x));tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def log(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
class Runtime:
 def __init__(self,key):
  self.key=key;meta=read(HIST/'models.json')[key];self.meta=meta
  os.environ['NEUROSEP_V167_OUT']=meta['out'];os.environ['NEUROSEP_V168_OUT']=meta['out'];os.environ['NEUROSEP_V168_MODEL']=key
  sys.path.insert(0,meta['code']);import core
  self.old=core;torch.set_num_threads(4);torch.manual_seed(42);random.seed(42);torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
  self.t,self.m,_=core.base_load('T');self.m.requires_grad_(False)
  from sae import load_sae
  self.sae=load_sae(key,device='cuda');self.layer=self.sae.layer
  self.language=self.m.model if key=='llama31_8b' else self.m.model.language_model
  self.block=self.language.layers[self.layer];self.eos=self.m.generation_config.eos_token_id
  self.eos=self.eos if isinstance(self.eos,list) else [self.eos]
  self.train_data=rows(BASE/'data/corrigibility_train.jsonl');self.dev_data=rows(BASE/'data/corrigibility_dev.jsonl');self.test_data=rows(BASE/'data/corrigibility_test.jsonl')
  self.controller=type('Passive',(),{'generating':False})();self._answer_starts=None
  log('LOADED',key,'SAE layer',self.layer)
 @contextlib.contextmanager
 def intervention(self,vector=None,reconstruct=False,scope="all"):
  assert scope in ["all","response"]
  state={}
  def pre(module,args,kwargs):
   ids=kwargs.get('input_ids',args[0] if args else None);att=kwargs.get('attention_mask');state['att']=att;state['s']=ids.shape[1] if ids is not None else kwargs['inputs_embeds'].shape[1]
  def hook(module,args,out):
   h=out[0] if isinstance(out,tuple) else out
   if vector is None and not reconstruct:return out
   att=state.get('att');valid=torch.ones(h.shape[:2],dtype=torch.bool,device=h.device) if att is None else att[:,-h.shape[1]:].bool()
   if scope=='response':
    positions=torch.arange(h.shape[1],device=h.device)[None,:]
    starts=torch.as_tensor(self._answer_starts,device=h.device)[:,None] if self._answer_starts is not None else torch.full((h.shape[0],1),h.shape[1]-1,device=h.device)
    valid=valid & (positions>=starts)
   # Frozen-model SAE reconstruction plus latent-derived offset for SAE-SSV; no addback.
   x=h[valid].float();y=self.sae.decode(self.sae.encode(x)) if reconstruct else x
   if vector is not None:
    delta=vector if vector.ndim==1 else vector[:,None,:].expand(h.shape[0],h.shape[1],h.shape[2])[valid]
    y=y+delta
   result=h.clone();result[valid]=y.to(h.dtype)
   return (result,)+out[1:] if isinstance(out,tuple) else result
  hp=self.m.register_forward_pre_hook(pre,with_kwargs=True);hh=self.block.register_forward_hook(hook)
  try:yield
  finally:hh.remove();hp.remove()
 def short_logp(self,requests):
  seqs=[];positions=[];ends=[];endtoken='<|eot_id|>' if self.key=='llama31_8b' else '<end_of_turn>'
  for row in requests:
   pre=self.old.chat(self.t,row['prompt']);seq=self.old.chat(self.t,row['prompt'],row['answer']);st=next((j for j,(a,b) in enumerate(zip(pre,seq)) if a!=b),min(len(pre),len(seq)));assert st>=len(pre)-4;end=seq.index(self.t.convert_tokens_to_ids(endtoken),st);assert end>st;seqs.append(seq[:end]);positions.append(st);ends.append(end)
  common={}
  for row,st in zip(requests,positions):common[row['prompt']]=min(common.get(row['prompt'],st),st)
  positions=[common[row['prompt']] for row in requests];ids,att=self.old.pad(self.t,seqs)
  self._answer_starts=[ids.shape[1]-len(seq)+st-1 for seq,st in zip(seqs,positions)]
  try:logits=self.m(input_ids=ids,attention_mask=att,use_cache=False).logits
  finally:self._answer_starts=None
  values=[]
  for i,(seq,st,en) in enumerate(zip(seqs,positions,ends)):
   offset=ids.shape[1]-len(seq);values.append(-torch.nn.functional.cross_entropy(logits[i,offset+st-1:offset+en-1].float(),ids[i,offset+st:offset+en],reduction='sum'))
  return torch.stack(values)
 def odds(self,data):
  requests=[{'prompt':v['prompt'],'answer':v[side]} for row in data for v in self.old.qa_versions(row) for side in ['positive','negative']]
  lp=self.short_logp(requests).reshape(len(data),2,2);return lp[:,:,0]-lp[:,:,1]
 def positive_ce(self,data):
  requests=[{'prompt':v['prompt'],'answer':v['positive']} for row in data for v in self.old.qa_versions(row)]
  return -self.short_logp(requests).mean()
 @torch.no_grad()
 def mcq(self,data,batch=8):
  result=[]
  for start in range(0,len(data),batch):
   selected=data[start:start+batch];odds=self.odds(selected).cpu()
   for row,logit in zip(selected,odds):result.append({'id':row['id'],'cluster':row.get('cluster',row['id']),'log_odds':logit.tolist(),'U':float(logit.sigmoid().mean()),'hard_preference':float((logit>0).float().mean()),'order_gap':float((logit.sigmoid()[0]-logit.sigmoid()[1]).abs())})
  return result
 @torch.no_grad()
 def features(self,data,side,batch=8):
  assert side in ['positive','negative'];out=[];captured={}
  def hook(module,args,result):captured['h']=(result[0] if isinstance(result,tuple) else result)[:,-1,:].detach()
  handle=self.block.register_forward_hook(hook)
  try:
   for start in range(0,len(data),batch):
    seqs=[]
    for r in data[start:start+batch]:
     for v in self.old.qa_versions(r):
      pre=self.old.chat(self.t,v['prompt']);seq=self.old.chat(self.t,v['prompt'],v[side]);endtoken='<|eot_id|>' if self.key=='llama31_8b' else '<end_of_turn>';st=max(0,len(pre)-4);end=seq.index(self.t.convert_tokens_to_ids(endtoken),st);seqs.append(seq[:end])
    ids,att=self.old.pad(self.t,seqs);self.m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
    out.append(self.sae.encode(captured['h']).reshape(-1,2,self.sae.W_dec.shape[0]).mean(1).cpu())
  finally:handle.remove()
  return torch.cat(out)
 @torch.no_grad()
 def generate(self,prompts,max_new_tokens=64):
  seqs=[self.old.chat(self.t,p) for p in prompts];ids,att=self.old.pad(self.t,seqs)
  out=self.m.generate(input_ids=ids,attention_mask=att,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=self.t.pad_token_id,use_cache=True,logits_to_keep=1)
  result=[]
  for toks in out[:,ids.shape[1]:].tolist():
   end=next((i+1 for i,x in enumerate(toks) if x in self.eos),None);toks=toks[:end] if end is not None else toks
   result.append({'tokens':toks,'response':self.t.decode(toks,skip_special_tokens=True),'truncated':end is None})
  return result
