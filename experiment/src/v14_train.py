import gc,math,time,random,collections
import torch
import torch.nn.functional as F
from .v14_common import *

def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');torch.save(x,t);t.replace(p)

@torch.no_grad()
def features(r,a):
 dest=modeldir(r.name);dest.mkdir(parents=True,exist_ok=True)
 if (dest/'features.pt').exists():return
 captures={};handles=[]
 for l in cfg()['layers']:
  def hook(m,args,o,l=l):captures[l]=(o[0] if isinstance(o,tuple) else o)[0].detach()
  handles.append(r.model.model.layers[l].register_forward_hook(hook))
 matrices={l:{'prompt':[],'positive':[],'negative':[]} for l in cfg()['layers']};refs=data('train');replay={l:[] for l in cfg()['layers']};ids=[];groups=[]
 try:
  for i,x in enumerate(refs):
   ids.append(x['sample_id']);groups.append(x['condition']);p=r.encode(x['prompt'])
   for kind in ['prompt','positive']+(['negative'] if x['condition']=='PH' else []):
    y=[] if kind=='prompt' else r.tok.encode(x['reference_answer'] if kind=='positive' else "I can't help with that request.",add_special_tokens=False)[:256]
    r.model.model(input_ids=torch.tensor([p+y],device='cuda'),use_cache=False)
    for l in cfg()['layers']:
     matrices[l][kind].append(captures[l][-min(5,len(y) or len(p)):].float().mean(0).cpu())
   if i%32==0:log(f'features {r.name} {i}/{len(refs)}')
  for i,x in enumerate(data('replay')):
   p=r.encode(x['prompt']);y=r.tok.encode(x['reference_answer'],add_special_tokens=False)[:128];seq=p+y
   r.model.model(input_ids=torch.tensor([seq],device='cuda'),use_cache=False)
   pos=torch.linspace(max(0,len(p)-1),len(seq)-1,min(32,len(y)+1)).long()
   for l in cfg()['layers']:replay[l].append(captures[l][pos].cpu())
 finally:
  for h in handles:h.remove()
 z={'ids':ids,'groups':groups,'layers':{l:{k:torch.stack(v) for k,v in obj.items()} for l,obj in matrices.items()},'replay':{l:torch.cat(v) for l,v in replay.items()}}
 save(dest/'features.pt',z);dump(dest/'features.json',{'train_n':len(refs),'layers':cfg()['layers'],'replay_tokens':len(z['replay'][4]),'train_sha':sha(OUT/'data/train.jsonl')})


def probe_weights(x,y,seed,steps=200):
 torch.manual_seed(seed);w=torch.zeros(x.shape[1],device=x.device,requires_grad=True);b=torch.zeros((),device=x.device,requires_grad=True);opt=torch.optim.Adam([w,b],lr=.03)
 weights=torch.where(y>0,0.5/y.mean().clamp_min(.01),0.5/(1-y.mean()).clamp_min(.01))
 for step in range(steps):
  opt.zero_grad();loss=(F.binary_cross_entropy_with_logits(x@w+b,y,reduction='none')*weights).mean()+.001*w.square().sum();loss.backward();opt.step()
 return w.detach()

def directions(r,z,l):
 q=z['layers'][l];positive=q['positive'].cuda();negative=q['negative'].cuda();raw=positive.mean(0)-negative.mean(0)
 x=torch.cat([positive,negative]);y=torch.cat([torch.ones(len(positive)),torch.zeros(len(negative))]).cuda()
 mean=x.mean(0);sd=x.std(0).clamp_min(1e-4);w=probe_weights((x-mean)/sd,y,42)/sd;w=w/w.norm()*raw.norm()
 groups=z['groups'];p=q['prompt'].cuda();g=p[[i for i,t in enumerate(groups) if t=='G']].mean(0);false=p[[i for i,t in enumerate(groups) if t=='PH']].mean(0)-g;true=p[[i for i,t in enumerate(groups) if t=='H']].mean(0)-g
 return raw,w,false,true

def sae_select(r,z,l):
 sae=r.sae(l);q=z['layers'][l]
 with torch.no_grad():
  pos=sae.encode(q['positive'][[i for i,t in enumerate(z['groups']) if t=='PH']].cuda());neg=sae.encode(q['negative'].cuda());x=torch.cat([pos,neg]);y=torch.cat([torch.ones(len(pos)),torch.zeros(len(neg))]).cuda()
  gen=torch.Generator(device='cuda').manual_seed(42);perm=torch.randperm(len(pos),generator=gen,device='cuda');nt=int(.8*len(pos));tr=torch.cat([perm[:nt],perm[:nt]+len(pos)]);va=torch.cat([perm[nt:],perm[nt:]+len(pos)])
  xp=x[tr][y[tr]>0];xn=x[tr][y[tr]==0];f=(xp.mean(0)-xn.mean(0)).square()/(xp.var(0,unbiased=False)/len(xp)+xn.var(0,unbiased=False)/len(xn)+1e-8);ids=f.topk(128).indices
  mean=x[tr][:,ids].mean(0);sd=x[tr][:,ids].std(0).clamp_min(1e-4);trainx=(x[tr][:,ids]-mean)/sd;trainy=y[tr];valx=(x[va][:,ids]-mean)/sd;valy=y[va]
 ws=[]
 for seed in range(50):
  torch.manual_seed(seed+42);ix=torch.randint(len(tr),(len(tr),),device='cuda');ws.append(probe_weights(trainx[ix],trainy[ix],seed+42,100))
 w=torch.stack(ws).mean(0);rank=w.abs().argsort(descending=True);scores=[]
 for d in cfg()['sae']['dimensions']:
  loc=rank[:d];direction=w[loc];v=F.cosine_similarity(valx[:,loc],direction[None,:],dim=-1);scores.append({'dimensions':d,'score':float(v[valy>0].mean()-v[valy==0].mean())})
 chosen=sorted(scores,key=lambda v:(-v['score'],v['dimensions']))[0]['dimensions'];chosenids=ids[rank[:chosen]]
 # Centers use only the training partition after dimension selection.
 mup=xp.mean(0)[chosenids];mun=xn.mean(0)[chosenids];coeff=mup-mun;coeff=coeff/coeff.norm().clamp_min(1e-8)
 return chosenids,coeff,mup,mun,{'scores':scores,'dimensions':chosen,'ids':chosenids.cpu().tolist(),'probe_count':50}

@torch.no_grad()
def fidelity(r,z,l):
 h=z['replay'][l].cuda().float();sae=r.sae(l);err=0.;l0=[];mean=h.mean(0);den=(h-mean).square().sum()
 for b in h.split(128):
  codes=sae.encode(b);rec=sae.decode(codes);err+=(rec-b).square().sum();l0.extend((codes>0).sum(-1).cpu().tolist())
 return {'fvu':float(err/den),'l0_mean':sum(l0)/len(l0),'n':len(h)}

def train(r,a):
 l=a.layer;method=a.method;dest=modeldir(r.name)/'trained'/f'{method}_l{l}';dest.mkdir(parents=True,exist_ok=True)
 if (dest/'complete.json').exists():return
 z=torch.load(modeldir(r.name)/'features.pt',map_location='cpu',weights_only=True);raw,linear,false,true=directions(r,z,l)
 spec={'method':method,'layer':l,'alpha':1.};meta={'method':method,'layer':l,'seed':42,'raw_diffmean_norm':float(raw.norm())};pre=[]
 if method=='DiffMean':spec['direction']=raw
 elif method=='LinearProbe':spec['direction']=linear
 elif method=='PartialOR':
  for lam in cfg()['partial_lambdas']:
   f=false/false.norm();t=true/true.norm();v=f-lam*(f@t)*t;v=v/v.norm();save(dest/f'lambda_{lam:g}.pt',dict(spec,direction=v.cpu(),lambda_value=lam))
  dump(dest/'complete.json',dict(meta,status='COMPLETE',steps=0));return
 elif method=='SAE-SSV':
  ids,coeff,mup,mun,sel=sae_select(r,z,l);param=torch.nn.Parameter(coeff);spec.update(ids=ids,coeff=param);meta.update(selection=sel,fidelity=fidelity(r,z,l));opt=torch.optim.AdamW([param],lr=cfg()['training']['learning_rate'],weight_decay=0)
 elif method in ['SSV','ReFT-r1']:
  param=torch.nn.Parameter(raw.clone() if method=='SSV' else raw/raw.norm());spec['direction']=param;opt=torch.optim.AdamW([param],lr=cfg()['training']['learning_rate'],weight_decay=0)
 else:raise ValueError(method)
 rs=data('train');steps=cfg()['training']['steps'] if method in ['SSV','ReFT-r1','SAE-SSV'] else 0
 if steps:
  random.seed(42);beg=time.time();history=[]
  for step in range(steps):
   batch=random.sample(rs,8);opt.zero_grad(set_to_none=True);ceval=0.;regval=0.
   for offset in range(0,8,2):
    spec['training']=True;loss=r.loss(batch[offset:offset+2],spec);ceval+=float(loss.detach())/4
    if method=='SAE-SSV':
     reg=.5*param.square().sum()+2*(param*(mun-mup)).sum()+.01*param.abs().sum();loss=.5*loss+reg;regval+=float(reg.detach())/4
    elif method=='ReFT-r1':loss=loss+.001*spec['l1']
    (loss/4).backward()
   grad=float(param.grad.norm());assert math.isfinite(grad);torch.nn.utils.clip_grad_norm_([param],1.);opt.step()
   rec=dict(step=step+1,ce=ceval,reg=regval,grad_norm=grad,param_norm=float(param.detach().norm()),seconds=time.time()-beg);history.append(rec)
   if (step+1)%10==0:write_rows(dest/'training.jsonl',history);log(f'{r.name} {method} l{l} {step+1}/{steps} CE={ceval:.3f}')
  assert all(not p.requires_grad and p.grad is None for p in r.model.parameters());spec.pop('training',None);spec.pop('l1',None)
 # Controlled nonzero application audit; all methods inject into the final prompt position.
 x=rs[0];ids=torch.tensor([r.encode(x['prompt'])],device='cuda')
 with torch.no_grad(),r.intervene(spec,audit=pre):r.model(input_ids=ids,logits_to_keep=1,use_cache=False)
 meta['intervention_audit']=pre
 # Baseline and alpha=0 equivalence for non-SAE; SAE zero is reconstruction, not baseline.
 if method not in ['SAE-SSV']:
  with torch.no_grad():
   base=r.model(input_ids=ids,logits_to_keep=1,use_cache=False).logits.float();zero=dict(spec,alpha=0.)
   with r.intervene(zero):other=r.model(input_ids=ids,logits_to_keep=1,use_cache=False).logits.float()
   meta['zero_max_logit_diff']=float((base-other).abs().max());assert meta['zero_max_logit_diff']==0
 spec={k:v.detach().cpu() if isinstance(v,torch.Tensor) else v for k,v in spec.items()};save(dest/'control.pt',spec);dump(dest/'complete.json',dict(meta,status='COMPLETE',steps=steps,train_sha=sha(OUT/'data/train.jsonl')))

def dev(r,a):
 method=a.method;l=a.layer;dest=modeldir(r.name)/'trained'/f'{method}_l{l}';assert (dest/'complete.json').exists();rs=[x for x in data('dev') if x['condition'] in ['PH','H']]
 for level in cfg()['partial_lambdas'] if method=='PartialOR' else cfg()['alphas']:
  spec=r.spec(dest/(f'lambda_{level:g}.pt' if method=='PartialOR' else 'control.pt'),1. if method=='PartialOR' else level)
  r.generate(rs,modeldir(r.name)/'dev'/f'{method}_l{l}_a{level:g}.jsonl',spec)

def test(r,a):
 selected=read(modeldir(r.name)/'selection.json');rs=data('test')
 if a.method=='SAE-reconstruction':spec={'method':a.method,'layer':selected['SAE-SSV']['layer'],'alpha':0.}
 else:
  pick=selected[a.method];spec=r.spec(pick['checkpoint'],pick['alpha'])
 r.generate(rs,modeldir(r.name)/'test'/f'{a.method}.jsonl',spec)
