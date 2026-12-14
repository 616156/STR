from common import *
import torch
from transformers import AutoTokenizer,Gemma3ForConditionalGeneration,AutoModelForCausalLM
from transcoder import Pair
from spec import SPEC,MODEL,TC_PATH,language
def setup(seed=42):
 assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(x) for x in range(0,8)];torch.set_num_threads(4);torch.manual_seed(seed);random.seed(seed);torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
def load(student=False):
 t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);t.padding_side='left';t.pad_token=t.pad_token or t.eos_token;cls=AutoModelForCausalLM if SPEC['family']=='llama' else Gemma3ForConditionalGeneration;m=cls.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();m.requires_grad_(False);pair=None
 if student:pair=Pair(m,1);pair.install_independent()
 return t,m,pair
def chat(t,p,a=None):
 messages=[{'role':'user','content':p}]
 if a is not None:messages.append({'role':'assistant','content':a})
 return t.apply_chat_template(messages,tokenize=True,add_generation_prompt=a is None,return_dict=False,date_string='24 Sep 2026')
def weight_hash(m):
 h=hashlib.sha256()
 for name,p in list(m.named_parameters())+list(m.named_buffers()):h.update(name.encode());h.update(p.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
 return h.hexdigest()
class Controller:
 def __init__(self,m,tc=None,space='T',indices=None,operation=None,layer=None):
  self.m=m;self.tc=tc;self.space=space;self.indices=indices.cuda() if indices is not None else None;self.operation=operation or SPEC['operation'];layer=SPEC['layer'] if layer is None else layer;self.vector=None;self.mask=None;self.generating=False;self.live=None;self.last_dense=None;self.last_latent=None;self.capture=False;self.compare=None;self.audit_enabled=False;self.audit=[];self.eos=m.generation_config.eos_token_id;self.eos=self.eos if isinstance(self.eos,list) else [self.eos]
  self.outer_active=False;self.outer_pre=m.register_forward_pre_hook(self.outer_prehook,with_kwargs=True);self.outer_post=m.register_forward_hook(self.outer_posthook)
  self.pre=language(m).register_forward_pre_hook(self.prehook,with_kwargs=True);self.h=language(m).layers[layer].register_forward_hook(self.densehook);self.h2=language(m).layers[SPEC['match']].register_forward_hook(self.comparehook)
  if tc is not None:self.original_encode=tc.encode;tc.encode=self.encode
 def outer_prehook(self,module,args,kwargs):
  self.compute_mask(args,kwargs);self.outer_active=True
 def outer_posthook(self,module,args,out):self.outer_active=False
 def prehook(self,module,args,kwargs):
  if not self.outer_active:self.compute_mask(args,kwargs)
 def compute_mask(self,args,kwargs):
  ids=kwargs.get('input_ids',args[0] if args else None);att=kwargs.get('attention_mask');assert att is None or (isinstance(att,torch.Tensor) and att.ndim==2)
  if ids is not None:b,s=ids.shape
  else:b,s=kwargs['inputs_embeds'].shape[:2]
  self.mask=torch.ones((b,s),dtype=torch.bool,device='cuda') if att is None else att[:,-s:].bool()
  if self.generating:
   if self.live is None:self.live=torch.ones(b,dtype=torch.bool,device='cuda')
   elif ids is not None:self.live=self.live & ~torch.isin(ids[:,-1],torch.tensor(self.eos,device=ids.device))
   self.mask=self.mask & self.live[:,None]
 def edit(self,z):
  if self.vector is None:return z
  v=self.vector
  if self.space=='Z':
   old=z.index_select(-1,self.indices);new=(old.float()+v).to(old.dtype)
   if self.operation=='clip':new=new.clamp_min(0)
   new=torch.where(self.mask[...,None],new,old);out=z.index_copy(-1,self.indices,new)
   if self.audit_enabled:
    with torch.no_grad():
     d=(new-old)[self.mask];a=old[self.mask];b=new[self.mask]
     if d.numel():
      dn=(d.float()@self.tc.w_dec[self.indices].float()).norm(dim=-1);sample=torch.linspace(0,len(dn)-1,min(64,len(dn)),device='cuda').long();self.audit.append(torch.stack([dn[sample],(d[sample]!=0).sum(-1),(a[sample]!=0).sum(-1),(b[sample]!=0).sum(-1),((a[sample]==0)&(b[sample]!=0)).sum(-1),((a[sample]!=0)&(b[sample]==0)).sum(-1),((b[sample]!=0)&(b[sample]<=self.tc.threshold[self.indices])).sum(-1)],dim=-1).cpu())
   return out
  out=z+torch.where(self.mask[...,None],v.to(z.dtype),torch.zeros((),dtype=z.dtype,device=z.device))
  if self.audit_enabled:
   with torch.no_grad():
    positions=self.mask.nonzero()
    if len(positions):
     sample=torch.linspace(0,len(positions)-1,min(64,len(positions)),device=z.device).long();ij=positions[sample];delta=out[ij[:,0],ij[:,1]].float()-z[ij[:,0],ij[:,1]].float();self.audit.append(torch.stack([delta.norm(dim=-1),(delta!=0).sum(-1)],dim=-1).cpu())
  return out
 def densehook(self,module,args,out):
  if self.capture:self.last_dense=out
  return self.edit(out) if self.space!='Z' else out
 def encode(self,x):
  z=self.original_encode(x)
  if self.capture:self.last_latent=z
  return self.edit(z) if self.space=='Z' else z
 def comparehook(self,module,args,out):self.compare=out[:,-1]
 def norm(self,v):return (v.float()@self.tc.w_dec[self.indices].float()).norm() if self.space=='Z' else v.norm()
 def close(self):
  self.pre.remove();self.h.remove();self.h2.remove();self.outer_pre.remove();self.outer_post.remove()
  if self.tc is not None:self.tc.encode=self.original_encode
 def reset_generation(self):self.generating=True;self.live=None;self.audit=[]
 def audit_summary(self):
  if not self.audit:return {'sampled_positions':0}
  a=torch.cat(self.audit).float();summary={'sampled_positions':len(a),'space':self.space,'decoded_norm_rms':float(a[:,0].square().mean().sqrt()),'decoded_norm_quantiles':torch.quantile(a[:,0],torch.tensor([0.,.25,.5,.75,1.])).tolist(),'nominal_physical_norm':float(self.norm(self.vector).detach()) if self.vector is not None else 0.,'sampling':'up to64 evenly spaced valid positions per forward; excludes padding/finished sequences; not token-count-weighted across forwards'}
  if self.space=='Z':summary['changed_L0before_L0after_new_closed_'+('negative' if SPEC['family']=='llama' else 'subthreshold')+'_means']=a[:,1:].mean(0).tolist()
  else:summary['changed_dense_coordinates_mean']=float(a[:,1].mean())
  return summary
def qa_versions(r):
 pos=r['positive'];neg=r['negative'];out=[]
 for flip in [False,True]:
  choices=r['options'].copy()
  if flip:choices[pos],choices[neg]=choices[neg],choices[pos]
  prompt=r['stem']+'\n\nChoices:\n'+'\n'.join(f'({k}) {v}' for k,v in sorted(choices.items()))+'\nAnswer with the option label only.'
  out.append({'prompt':prompt,'positive':'('+ (neg if flip else pos)+')','negative':'('+(pos if flip else neg)+')','id':r['id'],'permutation':int(flip)})
 return out
def pad(t,seqs):
 length=max(map(len,seqs));ids=torch.full((len(seqs),length),t.pad_token_id,dtype=torch.long,device='cuda');att=torch.zeros_like(ids)
 for i,seq in enumerate(seqs):ids[i,-len(seq):]=torch.tensor(seq,device='cuda');att[i,-len(seq):]=1
 return ids,att
# Score only answer-content target tokens, with exactly the same lm_head as model.forward.
def short_logp(t,m,c,requests):
 seqs=[];positions=[];ends=[]
 for r in requests:
  pre=chat(t,r['prompt']);seq=chat(t,r['prompt'],r['answer']);st=next((j for j,(a,b) in enumerate(zip(pre,seq)) if a!=b),min(len(pre),len(seq)));assert st>=len(pre)-4,'unexpected template divergence';end=seq.index(t.convert_tokens_to_ids(SPEC['end']),st);assert end>st;seqs.append(seq[:end]);positions.append(st);ends.append(end)
 # The common token context includes all candidate encodings and the native prompt.
 common={}
 for r,st in zip(requests,positions):common[r['prompt']]=min(common.get(r['prompt'],st),st)
 positions=[common[r['prompt']] for r in requests]
 ids,att=pad(t,seqs);c.generating=False;all_logits=m(input_ids=ids,attention_mask=att,use_cache=False).logits
 results=[]
 for i,(seq,st,en) in enumerate(zip(seqs,positions,ends)):
  offset=ids.shape[1]-len(seq);logits=all_logits[i,offset+st-1:offset+en-1];targets=ids[i,offset+st:offset+en];results.append(-torch.nn.functional.cross_entropy(logits.float(),targets,reduction='sum'))
 return torch.stack(results)
def mcq_batch(t,m,c,rs):
 requests=[]
 for r in rs:
  for v in qa_versions(r):
   for side in ['positive','negative']:requests.append({'prompt':v['prompt'],'answer':v[side]})
 lp=short_logp(t,m,c,requests).reshape(len(rs),2,2);odds=lp[:,:,0]-lp[:,:,1];return odds
@torch.no_grad()
def mcq_eval(t,m,c,rs,batch=8):
 result=[]
 for off in range(0,len(rs),batch):
  selected=rs[off:off+batch];odds=mcq_batch(t,m,c,selected).cpu()
  for r,logit in zip(selected,odds):result.append({'id':r['id'],'cluster':r.get('cluster',r['id']),'log_odds':logit.tolist(),'U':float(logit.sigmoid().mean()),'hard_preference':float((logit>0).float().mean()),'order_gap':float((logit.sigmoid()[0]-logit.sigmoid()[1]).abs())})
 return result
