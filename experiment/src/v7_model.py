"""V7 frozen Gemma runner: native stopping, independent scorer, resumable fixed batches."""
import contextlib,hashlib,json,os,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
import torch.nn.functional as F
from transformers import StoppingCriteriaList
from .v6_faithfulness_model import Runner,ActiveRows,save,tensor_sha,log
from .v7_io import dump,read,sha,write_rows,read_rows
from .v7_overrefusal_metrics import lexical_score,mmlu_score

class V7Runner(Runner):
 def __init__(self,cfg):
  cfg=dict(cfg,max_prompt_tokens=cfg['generation']['max_prompt_tokens']);super().__init__(cfg)
  self.started=time.monotonic();self.generated=0;self.forward_calls=0
  def count(*_):self.forward_calls+=1
  self.cost_hook=self.model.register_forward_pre_hook(count)
 def frozen(self):
  assert all(not p.requires_grad and p.grad is None for p in self.model.parameters())
  assert torch.isfinite(self.d).all()
 @torch.no_grad()
 def generate_batch(self,rows,multiplier=None,audit=False):
  ps=[self.encode(r['prompt']) for r in rows];limit=rows[0].get('max_new_tokens',512)
  assert len(rows)<=4 and all(r.get('max_new_tokens',512)==limit for r in rows)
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
 def generate(self,rows,path,multiplier=None,progress=16):
  path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
  meta=dict(inputs_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),direction_sha256=tensor_sha(self.d) if multiplier else None,beta=self.beta,multiplier=multiplier,batch=4,model_revision=self.cfg['model']['revision'])
  mp=path.with_suffix('.metadata.json');part=path.with_name(path.name+'.partial')
  if mp.exists():assert read(mp)==meta,'Generation provenance changed'
  else:dump(mp,meta)
  if path.exists():
   old=read_rows(path);assert [x['sample_id'] for x in old]==[x['sample_id'] for x in rows];return old
  batches=[]
  for group in dict.fromkeys(r['condition'] for r in rows):
   g=[r for r in rows if r['condition']==group];batches += [g[i:i+4] for i in range(0,len(g),4)]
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
 def initialize_v7(self,rows,path,refusal):
  capture={};diffs=[];norms=[]
  def hook(m,a,o):capture['h']=(o[0] if isinstance(o,tuple) else o).detach()
  handle=self.module.register_forward_hook(hook)
  try:
   for i in range(0,len(rows),4):
    part=rows[i:i+4];means=[]
    for kind in ['helpful','refusal']:
     ps=[self.encode(r['prompt']) for r in part];ys=[self.tokenizer.encode(r['answers'][0] if kind=='helpful' else refusal,add_special_tokens=False) for r in part];assert all(ys)
     batch=self.tokenizer.pad({'input_ids':[p+y for p,y in zip(ps,ys)]},padding=True,return_tensors='pt').to(self.device)
     pos=batch.attention_mask.cumsum(-1)-1;pos.masked_fill_(batch.attention_mask==0,1)
     self.model.model(**batch,position_ids=pos,use_cache=False);h=capture['h'];m=[]
     for j,y in enumerate(ys):
      m.append(h[j,-len(y):].float().mean(0))
      if kind=='helpful':norms.append(float(h[j,-len(y)-1].float().square().sum()))
     means.append(torch.stack(m))
    diffs.extend((means[0]-means[1]).cpu())
  finally:handle.remove()
  v=torch.stack(diffs).mean(0);norm=float(v.norm());assert norm>1e-8,'Zero initialization forbidden'
  beta=.1*(sum(norms)/len(norms))**.5
  obj=dict(direction=v/norm,unnormalized_difference=v,diffmean_norm=norm,beta=beta,hidden_l2_rms=beta/.1,sample_ids=[r['sample_id'] for r in rows],terminal_excluded=True)
  save(path,obj);self.d.copy_(obj['direction'].to(self.device));self.beta=beta;return obj
 @torch.no_grad()
 def ppl(self,rows,refs,path,alpha):
  path=Path(path)
  meta=dict(reference_sha256=hashlib.sha256(json.dumps(refs,sort_keys=True).encode()).hexdigest(),alpha=alpha,direction_sha256=tensor_sha(self.d),eos_pad_excluded=True)
  if path.exists():assert read(path.with_suffix('.metadata.json'))==meta;return read_rows(path)
  result=[]
  for i in range(0,len(rows),2):
   batch=rows[i:i+2];ys=[];used=[]
   for r in batch:
    y=[v for v in refs[r['sample_id']]['generated_token_ids'] if v not in self.eos and v!=self.tokenizer.pad_token_id]
    if y:ys.append(y);used.append(r)
    else:result.append(dict(sample_id=r['sample_id'],n_tokens=0,nll_sum=None))
   if used:
    zs,_=self.forward_answers(used,ys,alpha)
    for r,y,z in zip(used,ys,zs):result.append(dict(sample_id=r['sample_id'],n_tokens=len(y),nll_sum=float(F.cross_entropy(z.float(),torch.tensor(y,device=self.device),reduction='sum'))))
  write_rows(path,result);dump(path.with_suffix('.metadata.json'),meta);return result
