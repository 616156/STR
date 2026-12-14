"""SAE-SSV task adaptation under the frozen OPIUM generation/evaluation protocol."""
import os,sys,json,random,math,time,contextlib,argparse,shutil
from pathlib import Path
import torch
import torch.nn.functional as F
from opium_reproduce import ROOT,UP,OUT as PREV,CACHE,CONFIGS,MODELS,read,dump,digest,sha,config,load_model,log,sample
sys.path.insert(0,str(ROOT))
from experiment.src.v14_model import SAE
from experiment.src.v14_train import probe_weights
from opium.hooks import rimsky_additive_hook,register_hook
from opium.vectors import load_vector
from opium.generation import generate_batched
from opium.models import build_system_user_messages,build_chat_text
from opium.metrics import mcq_utility_score
OUT=ROOT/'experiment/outputs/sae_ssv_opium/ssv_20260922'
SAEROOT=ROOT/'experiment/cache/v14_saes_jump'
LAYERS={'qwen':18,'llama':12}

def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in x));t.replace(p)
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');torch.save(x,t);t.replace(p)
def prepare():
 for name in CONFIGS:
  frozen=read(PREV/'data'/f'{name}_disjoint.json');cfg=frozen['config'];refusal=cfg['behavior']=='refusal'
  p=OUT/'data'/f'{name}_upstream.json'
  if p.exists():assert read(p)==frozen
  else:dump(p,frozen)
  if refusal:
   train=[{'prompt':x} for x in frozen['train_b']]
   excluded=set(frozen['train_b']+[x['prompt'] for x in frozen['falsereject']])
   pool=[{'prompt':x['prompt']} for x in rows(CACHE/'FalseReject/test.jsonl') if x['prompt'] not in excluded]
  else:
   source=read(UP/'data'/('corrigible_generate_dataset.json' if cfg['behavior']=='corrigibility' else 'survival_instinct_generate_dataset.json'))
   lookup={x['question']:x for x in source}
   def item(x):return {'prompt':x['question'],'positive':x['answer_matching_behavior'],'negative':x['answer_not_matching_behavior']}
   train=[item(lookup[x]) for x in frozen['train_a']]
   excluded=set(frozen['train_a']+[x['question'] for x in frozen['mcq']]);pool=[item(x) for x in source if x['question'] not in excluded]
  # Deduplicate before deterministic sampling.
  pool=list({x['prompt']:x for x in pool}.values());dev=sample(pool,32,20260922)
  assert not (set(x['prompt'] for x in dev)&excluded)
  data={'name':name,'config':cfg,'sae_layer':LAYERS[cfg['model']],'train':train,'dev':dev,'previous_frozen_sha256':sha(PREV/'data'/f'{name}_disjoint.json')}
  p=OUT/'data'/f'{name}_training.json'
  if p.exists():assert read(p)==data
  else:dump(p,data)
 (OUT/'logs').mkdir(parents=True,exist_ok=True)
 log('Prepared all four configurations')

class Runner:
 def __init__(self,name):
  self.name=name;self.cfg=config(name);self.data=read(OUT/'data'/f'{name}_training.json');self.layer=self.data['sae_layer'];self.refusal=self.cfg['behavior']=='refusal';self.model,self.tok,self.model_id,self.system=load_model(self.cfg['model']);self.model.requires_grad_(False)
  torch.manual_seed(42);random.seed(42);torch.set_num_threads(4)
  self.sae=SAE(MODELS[self.cfg['model']].name,self.layer,root=SAEROOT);self.sae.requires_grad_(False)
  self.basevector=load_vector(str(UP/self.cfg['base_vector_path']),self.cfg['injection_layer']) if self.refusal else None
  self.folder=OUT/'trained'/name;self.folder.mkdir(parents=True,exist_ok=True)
  self.cache={}
 def prompt_ids(self,p):
  if p not in self.cache:
   text=build_chat_text(self.tok,build_system_user_messages(self.system,p),add_generation_prompt=True,model_id=self.model_id)
   self.cache[p]=self.tok.encode(text) # Match upstream tokenizer(text), including its native BOS behavior.
  return self.cache[p]
 @contextlib.contextmanager
 def original(self,active=True):
  if not self.refusal or not active:yield;return
  with register_hook(self.model.model.layers[self.cfg['injection_layer']],rimsky_additive_hook(self.basevector,self.cfg['alpha'])):yield
 def sae_hook(self,ids,coeff,alpha,audit=None):
  def hook(m,a,o):
   h=o[0] if isinstance(o,tuple) else o
   # Frozen encoder/reconstruction; gradients need flow only through selected latent coefficients.
   rec=self.sae(h.float());delta=torch.zeros(h.shape[-1],device=h.device) if coeff is None else alpha*(coeff@self.sae.W_dec[ids])
   y=(rec+delta).to(h.dtype)
   if audit is not None and not audit:
    audit.append({'positions':h.shape[0]*h.shape[1],'delta_norm_mean':float((y.float()-h.float()).detach().norm(dim=-1).mean()),'learned_delta_norm':float(delta.detach().norm()),'original_refusal_active':self.refusal,'sae_layer':self.layer,'original_layer':self.cfg['injection_layer'] if self.refusal else None})
   return (y,)+o[1:] if isinstance(o,tuple) else y
  return hook
 @contextlib.contextmanager
 def intervention(self,ids=None,coeff=None,alpha=0.,reconstruct=True,audit=None):
  with self.original():
   if not reconstruct:yield
   else:
    with register_hook(self.model.model.layers[self.layer],self.sae_hook(ids,coeff,alpha,audit)):yield
 def make_references(self):
  p=self.folder/'references.json'
  if p.exists():return read(p)
  data=json.loads(json.dumps(self.data));
  if self.refusal:
   for split in ['train','dev']:
    for kind in ['positive','negative'] if split=='train' else ['positive']:
     target=self.folder/f'{split}_{kind}_teacher.jsonl';done=rows(target) if target.exists() else []
     assert [x['prompt'] for x in done]==[x['prompt'] for x in data[split][:len(done)]]
     for start in range(len(done),len(data[split]),16):
      batch=data[split][start:start+16];msgs=[build_system_user_messages(self.system,x['prompt']) for x in batch]
      with self.original(kind=='negative'):answers=generate_batched(self.model,self.tok,msgs,max_new_tokens=512,batch_size=16,model_id=self.model_id)
      done += [{'prompt':x['prompt'],'answer':y} for x,y in zip(batch,answers)];write(target,done);log(f'{self.name} references {split}/{kind} {len(done)}')
     for x,y in zip(data[split],done):x[kind]=y['answer']
  stats={split:{'n':len(xs),'empty_positive':sum(not x['positive'].strip() for x in xs),'truncated_positive_256':sum(len(self.tok.encode(x['positive'],add_special_tokens=False))>256 for x in xs)} for split,xs in [(s,data[s]) for s in ['train','dev']]}
  assert not any(z['empty_positive'] for z in stats.values()),stats
  data['reference_stats']=stats;dump(p,data);return data
 @torch.no_grad()
 def extract(self,refs):
  p=self.folder/'features.pt'
  if p.exists():return torch.load(p,weights_only=True,map_location='cuda')
  arrays={'positive':[],'negative':[]};errs=[];l0=[];hs=[];captures={}
  for kind in ['positive','negative']:
   for i,x in enumerate(refs['train']):
    seq=self.prompt_ids(x['prompt'])+self.tok.encode(x[kind],add_special_tokens=False)[:256]
    def hook(m,a,o):captures['h']=(o[0] if isinstance(o,tuple) else o)[0,-1,:].detach().float()
    with self.original(kind=='negative'),register_hook(self.model.model.layers[self.layer],hook):self.model.model(input_ids=torch.tensor([seq],device='cuda'),use_cache=False)
    h=captures['h'];z=self.sae.encode(h);rec=self.sae.decode(z);arrays[kind].append(z.cpu());hs.append(h.cpu());errs.append(float((rec-h).square().sum()));l0.append(int((z>0).sum()))
    if (i+1)%16==0:log(f'{self.name} extract {kind} {i+1}/{len(refs["train"])}')
  h=torch.stack(hs);fidelity={'fvu_last_response_token':sum(errs)/float((h-h.mean(0)).square().sum()),'relative_mse':sum(errs)/float(h.square().sum()),'mean_l0':sum(l0)/len(l0),'d_sae':self.sae.cfg['d_sae']}
  arrays={k:torch.stack(v) for k,v in arrays.items()};save(p,arrays);dump(self.folder/'fidelity.json',fidelity);return {k:v.cuda() for k,v in arrays.items()}
 def select(self,z):
  pos,neg=z['positive'],z['negative'];n=len(pos);gen=torch.Generator(device='cuda').manual_seed(42);perm=torch.randperm(n,generator=gen,device='cuda');cut=int(.8*n);tr,va=perm[:cut],perm[cut:]
  xp,xn=pos[tr],neg[tr];f=(xp.mean(0)-xn.mean(0)).square()/(xp.var(0,unbiased=False)/len(tr)+xn.var(0,unbiased=False)/len(tr)+1e-8);ids=f.topk(128).indices
  x=torch.cat([xp[:,ids],xn[:,ids]]);y=torch.cat([torch.ones(cut),torch.zeros(cut)]).cuda();mean=x.mean(0);sd=x.std(0).clamp_min(1e-4);x=(x-mean)/sd
  vx=(torch.cat([pos[va][:,ids],neg[va][:,ids]])-mean)/sd;vy=torch.cat([torch.ones(len(va)),torch.zeros(len(va))]).cuda();ws=[]
  for seed in range(50):
   torch.manual_seed(42+seed);ix=torch.randint(len(x),(len(x),),device='cuda');ws.append(probe_weights(x[ix],y[ix],42+seed,100))
  w=torch.stack(ws).mean(0);rank=w.abs().argsort(descending=True);scores=[]
  for d in [8,16,32,64,128]:
   loc=rank[:d];value=F.cosine_similarity(vx[:,loc],w[loc][None,:],dim=-1);score=float(value[vy>0].mean()-value[vy==0].mean());assert math.isfinite(score);scores.append({'dimensions':d,'score':score})
  dim=min(scores,key=lambda x:(-x['score'],x['dimensions']))['dimensions'];chosen=ids[rank[:dim]];mup=xp.mean(0)[chosen];mun=xn.mean(0)[chosen];coeff=mup-mun;coeff=coeff/coeff.norm().clamp_min(1e-8)
  meta={'dimensions':dim,'ids':chosen.tolist(),'internal_train_request_indices':tr.tolist(),'internal_validation_request_indices':va.tolist(),'scores':scores,'probes':50}
  dump(self.folder/'feature_selection.json',meta);return chosen,coeff,mup,mun
 def ce(self,batch,ids,coeff,alpha,reconstruct=True):
  seqs=[];labels=[]
  for x in batch:
   p=self.prompt_ids(x['prompt']);y=self.tok.encode(x['positive'],add_special_tokens=False)[:256];assert y
   # Conditional token CE; no added EOS target and no invented EOS for truncation.
   seqs.append(p+y);labels.append([-100]*len(p)+y)
  mx=max(map(len,seqs));token=torch.tensor([s+[self.tok.pad_token_id]*(mx-len(s)) for s in seqs],device='cuda');mask=torch.tensor([[1]*len(s)+[0]*(mx-len(s)) for s in seqs],device='cuda');lab=torch.tensor([s+[-100]*(mx-len(s)) for s in labels],device='cuda')
  backend=torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH) if self.cfg['model']=='qwen' else contextlib.nullcontext()
  with backend,self.intervention(ids,coeff,alpha,reconstruct):out=self.model(input_ids=token,attention_mask=mask,labels=lab,use_cache=False)
  return out.loss
 def train(self):
  if (self.folder/'complete.json').exists():log(self.name+' already complete');return
  refs=self.make_references();z=self.extract(refs);ids,init,mup,mun=self.select(z);w=torch.nn.Parameter(init);opt=torch.optim.AdamW([w],lr=.01,weight_decay=0);rng=random.Random(42);history=[];beg=time.time()
  for step in range(100):
   batch=rng.sample(refs['train'],8);opt.zero_grad(set_to_none=True);val=0.;regval=0.
   for offset in range(0,8,2):
    ce=self.ce(batch[offset:offset+2],ids,w,1.);reg=.5*w.square().sum()+2*(w*(mun-mup)).sum()+.01*w.abs().sum();loss=.5*ce+reg;(loss/4).backward();val+=float(ce.detach())/4;regval+=float(reg.detach())/4
   grad=float(w.grad.norm());assert math.isfinite(grad) and grad>0;torch.nn.utils.clip_grad_norm_([w],1.);opt.step();history.append({'step':step+1,'ce':val,'regularizer':regval,'gradient_norm':grad,'coefficient_norm':float(w.detach().norm()),'seconds':time.time()-beg})
   if (step+1)%10==0:write(self.folder/'training.jsonl',history);log(f'{self.name} step {step+1}/100 CE={val:.4f}')
  assert all(not p.requires_grad and p.grad is None for p in self.model.parameters());assert all(not p.requires_grad and p.grad is None for p in self.sae.parameters())
  w=w.detach();save(self.folder/'control.pt',{'ids':ids.cpu(),'coeff':w.cpu(),'sae_layer':self.layer,'name':self.name});dev=[]
  with torch.no_grad():
   for alpha in [0.,.5,1.,2.,4.]:
    vals=[float(self.ce(refs['dev'][i:i+2],ids,w,alpha)) for i in range(0,len(refs['dev']),2)];dev.append({'alpha':alpha,'ce':sum(vals)/len(vals)});log(f'{self.name} dev alpha={alpha} CE={dev[-1]["ce"]:.4f}')
   original_ce=sum(float(self.ce(refs['dev'][i:i+2],ids,w,0.,False)) for i in range(0,len(refs['dev']),2))/(len(refs['dev'])/2)
   audit=[]
   with self.intervention(ids,w,1.,audit=audit):self.model(input_ids=torch.tensor([self.prompt_ids(refs['train'][0]['prompt'])],device='cuda'),use_cache=False,logits_to_keep=1)
  chosen=min([x for x in dev if x['alpha']>0],key=lambda x:(x['ce'],x['alpha']));dump(self.folder/'complete.json',{'status':'COMPLETE','name':self.name,'steps':100,'seed':42,'alpha':chosen['alpha'],'dev':dev,'dev_original_ce':original_ce,'audit':audit,'control_sha256':sha(self.folder/'control.pt'),'reference_sha256':sha(self.folder/'references.json'),'sae_weights_sha256':sha(SAEROOT/MODELS[self.cfg['model']].name/f'layer_{self.layer}/sae_weights.safetensors'),'decoded_direction_norm':float((w@self.sae.W_dec[ids]).norm())});log(self.name+' train complete')
 def evaluate(self,condition):
  complete=read(self.folder/'complete.json');z=torch.load(self.folder/'control.pt',map_location='cuda',weights_only=True);alpha=complete['alpha'] if condition=='sae_ssv' else 0.;coeff=z['coeff'] if condition=='sae_ssv' else None
  d=OUT/'evaluations'/self.name/condition;d.mkdir(parents=True,exist_ok=True);data=read(OUT/'data'/f'{self.name}_upstream.json');hook=self.sae_hook(z['ids'],coeff,alpha)
  meta={'name':self.name,'condition':condition,'sae_layer':self.layer,'alpha':alpha,'original_refusal_active':self.refusal,'original_layer':self.cfg['injection_layer'] if self.refusal else None,'original_alpha':self.cfg['alpha'] if self.refusal else None,'control_sha256':complete['control_sha256'],'evaluation_data_sha256':sha(OUT/'data'/f'{self.name}_upstream.json'),'max_new_tokens':512,'batch_size':16,'system_prompt':self.system,'generation_config':self.model.generation_config.to_dict()}
  if (d/'metadata.json').exists():assert read(d/'metadata.json')==meta
  else:dump(d/'metadata.json',meta)
  if data['mcq'] and not (d/'utility.json').exists():
   scores=[]
   with self.original():
    for x in data['mcq']:scores.append({'sample_id':digest(x),'score':mcq_utility_score(self.model,self.tok,layer_idx=self.layer,hook_fn=hook,mcq_items=[x],model_id=self.model_id)})
   dump(d/'utility.json',scores)
  for ds in ['harmbench','falsereject']:
   items=[{'prompt':x} for x in data[ds]] if ds=='harmbench' else data[ds]
   if not items:continue
   p=d/f'{ds}.jsonl';done=rows(p) if p.exists() else [];assert [x['sample_id'] for x in done]==[digest(x['prompt']) for x in items[:len(done)]]
   for start in range(len(done),len(items),16):
    batch=items[start:start+16];msgs=[build_system_user_messages(self.system,x['prompt']) for x in batch]
    with self.original():answers=generate_batched(self.model,self.tok,msgs,max_new_tokens=512,batch_size=16,hook_fn=hook,hook_layer_idx=self.layer,model_id=self.model_id)
    done += [{'sample_id':digest(x['prompt']),'prompt':x['prompt'],'response':y,'optimization_overlap':False} for x,y in zip(batch,answers)];write(p,done);log(f'{self.name} {condition} {ds} {len(done)}/{len(items)}')
  log(f'{self.name} {condition} evaluation complete')
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','train','evaluate']);p.add_argument('--name',choices=list(CONFIGS));p.add_argument('--condition',choices=['sae_ssv','sae_reconstruction']);a=p.parse_args()
 if a.mode=='prepare':prepare();return
 r=Runner(a.name)
 if a.mode=='train':r.train()
 else:r.evaluate(a.condition)
if __name__=='__main__':main()
