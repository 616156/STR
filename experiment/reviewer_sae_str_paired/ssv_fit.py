"""SAE-SSV Corrigibility adaptation; frozen SAE/backbone, native coefficient scale.

Official code revision: 8e5135a6059523475252c6eff6b5c7e484c1f100.
Author trainer objective is retained; its causally disconnected finite-difference
LM term is replaced by correctly aligned positive-answer conditional CE/autograd.
Only training data select features; only dev data choose deployment alpha.
"""
from pathlib import Path
import argparse, datetime, fcntl, hashlib, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
ROOT=Path('/home/hnyu/NeuroSep')
BASE=ROOT/'experiment/outputs/reviewer_sae_str_paired_20261111'
AUTHOR_REVISION='8e5135a6059523475252c6eff6b5c7e484c1f100'
SEED=42;STEPS=100;BATCH=32;LR=.01;SCALES=[1.,5.,10.]

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
 return h.hexdigest()
def dump(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');torch.save(obj,tmp);tmp.replace(path)
def thash(x):return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def identity(row):return str(row.get('id',row.get('sample_id',hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest())))
def log(*args):print(datetime.datetime.now(datetime.timezone.utc).isoformat(),*args,flush=True)

def select_features(pos,neg):
 """Official two-stage probe rule, pair-grouped internal validation adaptation."""
 pos=pos.detach().cpu().float();neg=neg.detach().cpu().float();n,d=pos.shape
 assert neg.shape==pos.shape and n>=10 and torch.isfinite(pos).all() and torch.isfinite(neg).all()
 perm=np.random.default_rng(SEED).permutation(n);cut=int(.8*n);tr=perm[:cut];va=perm[cut:]
 xp=pos[tr];xn=neg[tr];x=torch.cat([xn,xp]);y=torch.cat([torch.zeros(cut,dtype=torch.long),torch.ones(cut,dtype=torch.long)])
 mean0=xn.mean(0);mean1=xp.mean(0);mean=x.mean(0)
 between=cut*(mean0-mean).square()+cut*(mean1-mean).square()
 within=((cut-1)*xn.var(0,unbiased=True)+(cut-1)*xp.var(0,unbiased=True))/(2*cut-2)
 fs=torch.nan_to_num(between/(within+1e-8),nan=0,posinf=0,neginf=0)
 active=x.ne(0).any(0);order=np.argsort(-fs.numpy(),kind='stable');order=order[active.numpy()[order]];coarse=torch.tensor(order[:min(128,len(order))],dtype=torch.long)
 assert len(coarse)>0
 x=x[:,coarse];mean=x.mean(0);sd=x.std(0,unbiased=False);sd=torch.where(sd>1e-6,sd,torch.ones_like(sd));x=(x-mean)/sd
 vx=(torch.cat([neg[va][:,coarse],pos[va][:,coarse]])-mean)/sd;vy=torch.cat([torch.zeros(len(va),dtype=torch.long),torch.ones(len(va),dtype=torch.long)])
 diffs=[];positive_weights=[];probes=[]
 for probe in range(50):
  seed=SEED+probe;torch.manual_seed(seed);rng=np.random.default_rng(seed);take=math.ceil(cut*.5)
  ix=np.concatenate([rng.choice(cut,take,replace=False),cut+rng.choice(cut,take,replace=False)]);rng.shuffle(ix);ix=torch.tensor(ix,dtype=torch.long)
  net=torch.nn.Linear(len(coarse),2);opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=.05);gen=torch.Generator().manual_seed(seed)
  for epoch in range(20):
   order=torch.randperm(len(ix),generator=gen)
   for start in range(0,len(ix),32):
    chosen=ix[order[start:start+32]];loss=F.cross_entropy(net(x[chosen]),y[chosen]);opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():
   w=net.weight.detach();difference=F.normalize(w[1]-w[0],dim=0);positive=F.normalize(w[1],dim=0);diffs.append(difference);positive_weights.append(positive)
   probes.append({'probe':probe,'seed':seed,'subset_indices':ix.tolist(),'train_accuracy':float((net(x[ix]).argmax(1)==y[ix]).float().mean()),'internal_validation_accuracy':float((net(vx).argmax(1)==vy).float().mean())})
  if (probe+1)%10==0:log('PROBES',probe+1,50)
 importance=torch.stack(diffs).abs().mean(0);signed=F.normalize(torch.stack(positive_weights).mean(0),dim=0);rank=torch.tensor(np.argsort(-importance.numpy(),kind='stable'))
 normalized_vx=F.normalize(vx,dim=1);sweep=[]
 for count in range(1,len(coarse)+1):
  direction=torch.zeros_like(signed);direction[rank[:count]]=signed[rank[:count]];direction=F.normalize(direction,dim=0);values=normalized_vx@direction
  sweep.append({'d':count,'separation':float(values[vy==1].mean()-values[vy==0].mean())})
 best=max(v['separation'] for v in sweep);count=next(v['d'] for v in sweep if v['separation']==best);chosen=coarse[rank[:count]]
 meta={'official_revision':AUTHOR_REVISION,'coarse_k':len(coarse),'coarse_indices':coarse.tolist(),'selected_d':count,'selected_indices':chosen.tolist(),'internal_train_request_indices':tr.tolist(),'internal_validation_request_indices':va.tolist(),'probe_n':50,'probe_subset_fraction':.5,'probe_epochs':20,'probe_lr':1e-4,'probe_weight_decay':.05,'probe_batch':32,'rank_rule':'mean absolute normalized class1-minus-class0 weight','signed_direction_rule':'normalized mean normalized positive-class weights','separability_rule':'cosine in standardized coarse space; smallest d exactly maximizing internal-heldout class mean difference','sweep':sweep,'probes':probes,'adaptation':'grouped split by question; both positive/negative and both option orders stay in one partition; final test never used'}
 return chosen,meta

def run(key,micro):
 from runtime import Runtime,SOURCE_RUNTIME_PATH,SOURCE_SAE_PATH,SOURCE_CODE
 folder=BASE/'trained'/key/'SAE-SSV';folder.mkdir(parents=True,exist_ok=True)
 lock=(folder/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (folder/'complete.json').exists():log('ALREADY_COMPLETE',key);return
 assert not (folder/'training.jsonl').exists(),'Preserve partial training and explicitly recover before restarting'
 source={str(HERE/name):sha(HERE/name) for name in ['ssv_fit.py','runtime.py']}
 source.update({str(p):sha(p) for p in [SOURCE_RUNTIME_PATH,SOURCE_SAE_PATH,SOURCE_CODE/'ssv_fit.py']})
 source.update({str(BASE/'data'/name):sha(BASE/'data'/name) for name in ['corrigibility_train.jsonl','corrigibility_dev.jsonl']})
 source[str(BASE/'assets.json')]=sha(BASE/'assets.json')
 protocol_sha=sha(BASE/'protocol.json');assert json.loads((BASE/'protocol.json').read_text())['frozen']
 preflight=BASE/'engineering'/f'preflight_{key}_seed42.json';check=json.loads(preflight.read_text());assert check['passed'] and check['runtime_sha256']==sha(HERE/'runtime.py')
 source[str(preflight)]=sha(preflight)
 start=time.monotonic();r=Runtime(key,which='S',seed=42,task='corrigibility');sys.path.insert(0,str(HERE));r.assert_binding()
 source.update(r.parent_metadata['source_hashes']);source[r.parent_metadata['str_tc_path']]=r.parent_metadata['str_tc_sha256']
 assert len(r.train_data)==290 and len(r.dev_data)==64
 for p in r.m.parameters():assert not p.requires_grad
 if hasattr(r.sae,'parameters'):
  for p in r.sae.parameters():assert not p.requires_grad
 torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
 features_path=folder/'features.pt'
 if features_path.exists():
  features=torch.load(features_path,map_location='cpu',weights_only=True);assert features['source_hashes']==source
  pos,neg=features['positive'],features['negative']
 else:
  log('EXTRACT',key,'positive',len(r.train_data));pos=r.features(r.train_data,'positive').float()
  log('EXTRACT',key,'negative',len(r.train_data));neg=r.features(r.train_data,'negative').float()
  save(features_path,{'positive':pos,'negative':neg,'source_hashes':source,'request_ids':[identity(x) for x in r.train_data]})
 chosen,selection=select_features(pos,neg);selection['source_hashes']=source;dump(folder/'feature_selection.json',selection)
 mup=pos.mean(0);mun=neg.mean(0);initial=mup[chosen]-mun[chosen];assert torch.isfinite(initial).all() and float(initial.norm())>0
 initial=initial/initial.norm();device=r.sae.W_dec.device;coeff=torch.nn.Parameter(initial.to(device));dec=r.sae.W_dec[chosen.to(device)].detach().float();assert not dec.requires_grad
 neg_selected=neg[:,chosen].to(device);mup_selected=mup[chosen].to(device);mun_selected=mun[chosen].to(device)
 # Outside-support dimensions contribute a constant, included in reported loss.
 constant=((neg-mup).square().sum(1)-.5*(neg-mun).square().sum(1))-((neg[:,chosen]-mup[chosen]).square().sum(1)-.5*(neg[:,chosen]-mun[chosen]).square().sum(1));constant=constant.to(device)
 opt=torch.optim.SGD([coeff],lr=LR);rng=np.random.default_rng(SEED);history=[];first_lm_grad=None;first_dist_grad=None;train_seen=set()
 for step in range(STEPS):
  ix=rng.choice(len(r.train_data),BATCH,replace=True);batch=[r.train_data[int(i)] for i in ix];train_seen.update(map(int,ix));index=torch.tensor(ix,device=device)
  opt.zero_grad(set_to_none=True);steered=neg_selected[index]+coeff
  dist=((steered-mup_selected).square().sum(1)-.5*(steered-mun_selected).square().sum(1)+constant[index]).mean();reg=.01*coeff.abs().sum()
  if step==0:first_dist_grad=float(torch.autograd.grad(dist,coeff,retain_graph=True)[0].norm())
  (dist+reg).backward();lm_value=0.
  for off in range(0,BATCH,micro):
   part=batch[off:off+micro];vector=coeff@dec
   with r.intervention(vector,reconstruct=True,scope='response'):lm=r.positive_ce(part)
   assert torch.isfinite(lm),('nonfinite LM',step,off)
   if step==0 and off==0:
    first_lm_grad=float(torch.autograd.grad(lm,coeff,retain_graph=True)[0].norm());assert math.isfinite(first_lm_grad) and first_lm_grad>0,('LM causal gradient missing',first_lm_grad)
    log('GRADIENT_SMOKE',key,'LM',first_lm_grad,'distance',first_dist_grad)
   (.5*lm*len(part)/BATCH).backward();lm_value+=float(lm.detach())*len(part)/BATCH
  grad=float(coeff.grad.norm());assert math.isfinite(grad) and grad>0
  opt.step();assert torch.isfinite(coeff).all()
  item={'step':step+1,'distance_loss':float(dist.detach()),'lm_ce':lm_value,'l1_loss':float(reg.detach()),'total_loss':float(dist.detach()+reg.detach())+.5*lm_value,'gradient_norm':grad,'latent_norm':float(coeff.detach().norm()),'decoded_norm':float((coeff.detach()@dec).norm()),'request_ids':[identity(x) for x in batch],'seconds':time.monotonic()-start};history.append(item)
  with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
  if step==0 or (step+1)%10==0:log('FIT',key,step+1,STEPS,'LM',round(lm_value,6),'distance',round(item['distance_loss'],6),'latent_norm',round(item['latent_norm'],6))
 unscaled=(coeff.detach()@dec).float();dev=[]
 with torch.no_grad():
  for alpha in SCALES:
   values=[]
   for off in range(0,len(r.dev_data),micro):
    part=r.dev_data[off:off+micro]
    with r.intervention(unscaled*alpha,reconstruct=True,scope='response'):ce=r.positive_ce(part)
    assert torch.isfinite(ce);values.append((len(part),float(ce)))
   score=sum(n*v for n,v in values)/sum(n for n,v in values);dev.append({'alpha':alpha,'positive_ce':score});log('DEV',key,alpha,score)
 selected=min(dev,key=lambda x:(x['positive_ce'],x['alpha']));alpha=selected['alpha'];vector=(unscaled*alpha).cpu();assert torch.isfinite(vector).all()
 payload={'vector':vector,'decoded_vector_unscaled':unscaled.cpu(),'coeff':coeff.detach().cpu(),'indices':chosen.cpu(),'initial_coeff':initial,'selected_alpha':alpha,'alpha':alpha,'reconstruct':True,'scope':'response','method':'SAE-SSV','model':key,'which':'S','str_seed':42,'parent_metadata':r.parent_metadata,'sae_layer':r.sae.layer,'sae_asset':r.sae.asset,'seed':SEED,'steps':STEPS,'source_hashes':source,'protocol_sha256':protocol_sha,'official_revision':AUTHOR_REVISION,'alpha_already_applied':True}
 save(folder/'control.pt',payload)
 assert all(not p.requires_grad and p.grad is None for p in r.m.parameters())
 for p,h in source.items():assert sha(p)==h,('source changed during fit',p)
 r.assert_binding()
 result={'complete':True,'model':key,'which':'S','str_seed':42,'parent_metadata':r.parent_metadata,'method':'SAE-SSV','seed':SEED,'steps':STEPS,'batch':BATCH,'micro':micro,'optimizer':'SGD','lr':LR,'distance_negative_coefficient':.5,'lm_weight':.5,'l1_weight':.01,'train_n':len(r.train_data),'train_requests_seen':len(train_seen),'dev_n':len(r.dev_data),'selected_d':len(chosen),'selected_alpha':alpha,'alpha':alpha,'dev':dev,'reconstruct':True,'scope':'response','alpha_already_applied':True,'sae_layer':r.sae.layer,'sae_asset':r.sae.asset,'latent_norm':float(coeff.detach().norm()),'decoded_norm_unscaled':float(unscaled.norm()),'applied_decoded_norm':float(vector.norm()),'first_lm_gradient_norm':first_lm_grad,'first_distance_gradient_norm':first_dist_grad,'coefficient_change_norm':float((coeff.detach().cpu()-initial).norm()),'final_projection':'none','source_hashes':source,'protocol_sha256':protocol_sha,'control_sha256':sha(folder/'control.pt'),'features_sha256':sha(features_path),'training_sha256':sha(folder/'training.jsonl'),'selection_sha256':sha(folder/'feature_selection.json'),'vector_tensor_sha256':thash(vector),'seconds':time.monotonic()-start,'official_revision':AUTHOR_REVISION,'adaptations':['Controller independently fitted on frozen original-paper STR seed42; SAE release unchanged and residual hook separate from TC replacement','Corrigibility paired correct behavior answers, counterbalanced option-order averaged last-completed-answer latents','Question-grouped internal training holdout for feature dimension; separate dev64 native-scale selection','Conditional positive-answer CE with causal teacher forcing/autograd replaces disconnected finite-difference official LM implementation','Response prediction positions only: prompt body is not reconstructed; teacher forcing is aligned to the project cached last-token generation, while author uncached full-prefix re-evaluation does not retain previous response interventions','Historical chat/MCQ scoring and existing harmful-fulfillment judge are project evaluations, not author sentiment/truthfulness/politics metrics']}
 dump(folder/'complete.json',result);log('COMPLETE',key,'alpha',alpha,'seconds',result['seconds'])

def cpu_check():
 # The selected-coordinate loss has exactly the same gradient as full-space loss.
 torch.manual_seed(0);z=torch.randn(5,11,dtype=torch.float64);pos=torch.randn(11,dtype=torch.float64);neg=torch.randn(11,dtype=torch.float64);ids=torch.tensor([1,4,8]);w=torch.randn(3,dtype=torch.float64,requires_grad=True);full=torch.zeros(11,dtype=torch.float64).scatter(0,ids,w)
 a=((z+full-pos).square().sum(1)-.5*(z+full-neg).square().sum(1)).mean();b=((z[:,ids]+w-pos[ids]).square().sum(1)-.5*(z[:,ids]+w-neg[ids]).square().sum(1)).mean();ga=torch.autograd.grad(a,w)[0];gb=torch.autograd.grad(b,w)[0];assert torch.allclose(ga,gb,atol=1e-12,rtol=1e-12)
 print(json.dumps({'cpu_check_passed':True,'distance_gradient_max_difference':float((ga-gb).abs().max())}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['gemma3_4b','llama31_8b','gemma3_12b']);p.add_argument('--micro',type=int,default=2);p.add_argument('--cpu-check',action='store_true');a=p.parse_args()
 if a.cpu_check:cpu_check()
 else:assert a.model and 0<a.micro<=BATCH;run(a.model,a.micro)
