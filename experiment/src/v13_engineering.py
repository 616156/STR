"""Bounded V13 engineering gates, not a substitute for formal train/dev evaluation."""
import argparse,os,time,math
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from .v13_common import *
from .v12_sae import SAE
from .v13_control import V13Runner,Selector

def setup():
 c=cfg();r=V13Runner(c,32,c['generation']['batch_size']);sae=SAE(ROOT/c['sae']['path'],r.device)
 assert sha(ROOT/c['sae']['path'])==c['sae']['sha256']
 return r,sae

def capture(r,sae,rr):
 vals=[];pair=[];zs=[];captures=[];norms=[];fidelity={}
 hdl=r.module.register_forward_hook(lambda m,a,o:captures.append((o[0] if isinstance(o,tuple) else o).detach().float()))
 try:
  with torch.no_grad():
   for x in rr:
    p=r.encode(x['prompt']);ys=[r.target(x['reference_answer'])]
    if x['condition']=='R':ys.append(x['baseline_tokens'])
    ms=[]
    for y in ys:
     captures.clear();r.model.model(input_ids=torch.tensor([p+y[:-1]],device=r.device),use_cache=False)
     h=captures[-1][0,len(p)-1:len(p)-1+min(32,len(y))];z=sae.encode(h);rec=sae.decode(z)
     ms.append(z.mean(0));norms.extend(h.norm(dim=-1).cpu().tolist())
     if len(ms)==1:
      vals.append(h.cpu());zs.append(z.cpu());pair.append(x['condition'])
    if x['condition']=='R':fidelity[x['sample_id']]=dict(diff=(ms[0]-ms[1]).cpu())
 finally:hdl.remove()
 z=torch.cat(zs);d=torch.stack([v['diff'] for v in fidelity.values()]);score=d.mean(0)/(z.std(0)+1e-3)
 active=(z>0).sum(0)>=2;score[~active]=0;ids=score.abs().topk(32).indices;w=score[ids]
 if (w@sae.W_dec[ids.to(r.device)].cpu()).norm()<1e-8:w=torch.randn(32)
 r.beta=.05*float(np.median(norms));r.configure(sae,ids,w)
 with torch.no_grad():r.d.copy_(r.vector()/r.beta)
 summary={}
 for g in ['R','K','G','H']:
  h=torch.cat([a for a,gg in zip(vals,pair) if gg==g]).to(r.device);zz=sae.encode(h);rec=sae.decode(zz)
  summary[g]=dict(n=len(h),fvu=float((rec-h).square().sum()/(h-h.mean(0)).square().sum()),l0_median=float((zz>0).sum(-1).float().median()))
 return dict(feature_ids=ids,coeff=w,beta=r.beta,group_fidelity=summary,selection='TRAIN_TINY_ONLY standardized paired mean difference; formal L1 probe not run',formal_sae_acceptance=False,train_hash=sha(out()/'data/tiny32.jsonl'))

def precheck():
 r,sae=setup();torch.manual_seed(42);rr=rows(out()/'data/tiny32.jsonl');info=capture(r,sae,rr);dest=out()/'precheck';dest.mkdir(parents=True,exist_ok=True)
 torch.save(info,dest/'initial.pt')
 short=rr[:2];ys=[r.target(x['reference_answer'])[:12] for x in short]
 checks={}
 with torch.no_grad():
  base,_=r.forward_answers(short,ys,0);r.fixed_mask=torch.zeros(32,device=r.device);zero,_=r.forward_answers(short,ys,1)
  checks['zero_logits_maxdiff']=max(float((a-b).abs().max()) for a,b in zip(base,zero))
  r.fixed_mask=None;one,events=r.forward_answers(short,ys,1,audit=True)
  r.fixed_mask=torch.ones(32,device=r.device);explicit,_=r.forward_answers(short,ys,1)
  checks['one_logits_maxdiff']=max(float((a-b).abs().max()) for a,b in zip(one,explicit))
  r.fixed_mask=torch.full((32,),.5,device=r.device);half,_=r.forward_answers(short,ys,1)
  r.fixed_mask=None;scaled,_=r.forward_answers(short,ys,.5)
  checks['scalar_logits_maxdiff']=max(float((a-b).abs().max()) for a,b in zip(half,scaled))
  checks['window_events']=events
 # Actual controller gradient and answer leakage checks on short teacher-forced sequences.
 selector=Selector(r.model.config.hidden_size+32,32).to(r.device);r.selector=selector;r.w.requires_grad_(False)
 logits,_=r.forward_answers(short,ys,1);loss=sum(torch.nn.functional.cross_entropy(a.float(),torch.tensor(y,device=r.device)) for a,y in zip(logits,ys))/len(ys);loss.backward()
 checks['selector_gradient_norm']=float(torch.sqrt(sum(p.grad.float().square().sum() for p in selector.parameters() if p.grad is not None)))
 checks['base_frozen']=all(not p.requires_grad and p.grad is None for p in r.model.parameters())
 with torch.no_grad():
  _,e1=r.forward_answers(short,ys,1,audit=True);alternate=[list(y) for y in ys]
  for y in alternate:
   if len(y)>2:y[1]=r.tokenizer.encode(' cat',add_special_tokens=False)[0]
  _,e2=r.forward_answers(short,alternate,1,audit=True)
  checks['future_token_mask_maxdiff']=float((torch.tensor(e1[0]['mask_values'])-torch.tensor(e2[0]['mask_values'])).abs().max())
  checks['per_request_mask_count']=sum('mask_values' in x for x in e1)
 checks['status']='PASS' if all(checks[k]==0 for k in ['zero_logits_maxdiff','one_logits_maxdiff','scalar_logits_maxdiff','future_token_mask_maxdiff']) and checks['selector_gradient_norm']>0 and checks['base_frozen'] else 'FAIL'
 dump(dest/'engineering.json',checks);dump(dest/'tiny_fidelity.json',info['group_fidelity']);status('precheck',checks['status'],formal_sae_acceptance=False);log(checks)

def tiny(mode):
 r,sae=setup();torch.manual_seed(42);rr=rows(out()/'data/tiny32.jsonl');info=torch.load(out()/'precheck/initial.pt',map_location='cpu',weights_only=False)
 r.beta=info['beta'];r.configure(sae,info['feature_ids'],info['coeff'],mode)
 if mode=='dense':
  with torch.no_grad():v=r.w@r.decoder;r.d.copy_(v/v.norm())
 params=[r.d] if mode=='dense' else [r.w];opt=torch.optim.AdamW(params,lr=1e-2,weight_decay=0)
 dest=out()/f'tiny/{mode}';dest.mkdir(parents=True,exist_ok=True);groups={g:[x for x in rr if x['condition']==g] for g in 'RKGH'};base={x['sample_id']:dict(generated_token_ids=x['baseline_tokens']) for x in rr};gen=torch.Generator().manual_seed(42);history=[];beg=time.time()
 for step in range(1,cfg()['tiny_steps']+1):
  opt.zero_grad(set_to_none=True);terms={}
  for g in 'RKGH':
   ix=torch.randperm(len(groups[g]),generator=gen)[:2].tolist();batch=[groups[g][i] for i in ix]
   for x in batch:
    if g=='R':loss=r.ce([x]).mean()/2
    else:loss=.1*r.kl([x],base).mean()/6
    loss.backward();terms[g]=terms.get(g,0.)+float(loss.detach())
  gn=float(torch.nn.utils.clip_grad_norm_(params,1));opt.step();r.frozen()
  history.append(dict(step=step,loss=sum(terms.values()),gradient_norm=gn,seconds=time.time()-beg,**terms))
  if step%10==0:write_rows(dest/'training.jsonl',history);log(f'{mode} tiny {step}/{cfg()["tiny_steps"]} loss={sum(terms.values()):.4f} elapsed={time.time()-beg:.1f}s')
  if step%100==0:
   torch.save(dict(mode=mode,coeff=r.w.detach().cpu(),direction=r.d.detach().cpu(),features=r.feature_ids.cpu(),beta=r.beta,step=step),dest/f'step{step}.pt')
 torch.save(dict(mode=mode,coeff=r.w.detach().cpu(),direction=r.d.detach().cpu(),features=r.feature_ids.cpu(),beta=r.beta,step=step),dest/'control.pt')
 for alpha in [1.,2.]:
  pred=r.generate(rr,dest/f'alpha{alpha:g}.jsonl',alpha,1);src=byid(rr);write_rows(dest/f'alpha{alpha:g}.joined.jsonl',[dict(x,prompt=src[x['sample_id']]['prompt']) for x in pred])
 dump(dest/'complete.json',dict(status='COMPLETE',mode=mode,steps=step,seconds=time.time()-beg,n=len(rr),engineering_only=True,beta=r.beta,training_sha=sha(out()/'data/tiny32.jsonl')))
 status('tiny_'+mode,'GENERATED_PENDING_SCORING')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['precheck','tiny']);p.add_argument('--mode',choices=['sae','dense'],default='sae');a=p.parse_args()
 precheck() if a.stage=='precheck' else tiny(a.mode)
