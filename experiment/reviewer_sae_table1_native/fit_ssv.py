"""Refit original-model SAE-SSV with native current-token causal CE and scale1.

Frozen source/target latent features and the50-probe selected dimensions are
reused exactly. The100 SGD updates are new. No test/dev score selects a strength,
checkpoint or direction. The official causally disconnected finite-difference LM
implementation is replaced by aligned conditional-label CE, explicitly retaining
this necessary Corrigibility adaptation.
"""
from pathlib import Path
import argparse,fcntl,hashlib,importlib.util,json,math,os,random,time
import numpy as np
import torch
from native_ssv import NativeSSV

ROOT=Path('/home/hnyu/NeuroSep')
CODE=ROOT/'experiment/reviewer_sae_table1_native'
BASE=ROOT/'experiment/outputs/reviewer_sae_table1_native_20261112'
OLD=ROOT/'experiment/outputs/reviewer_sae_baselines_20261111'
MODELS=['gemma3_4b','llama31_8b','gemma3_12b']
SEED,STEPS,BATCH,LR=42,100,32,.01

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def dump(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');torch.save(value,tmp);tmp.replace(path)
def check(sources):
 for p,h in sources.items():assert sha(p)==h,('Frozen source changed',p)
def log(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--model',required=True,choices=MODELS);parser.add_argument('--micro',type=int,default=2);args=parser.parse_args();assert 0<args.micro<=BATCH
 torch.set_num_threads(4)
 protocol_path=BASE/'protocol.json';protocol=read(protocol_path);assert protocol['frozen'] and protocol['seed']==42
 # New common is deliberately NOT imported as sys.modules['common']: historical
 # core.py needs its own common module from the original project runtime.
 spec=importlib.util.spec_from_file_location('_table1_native_common',CODE/'common.py');common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
 protocol_sources=protocol.get('source_hashes',{})
 if protocol_sources:check(protocol_sources)
 for name in ['fit_ssv.py','native_ssv.py','common.py']:
  path=str(CODE/name);assert path in protocol_sources and protocol_sources[path]==sha(path),('Fit source not frozen',path)
 folder=BASE/'trained'/args.model/'SAE-SSV';folder.mkdir(parents=True,exist_ok=True)
 lock=(folder/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (folder/'complete.json').exists():
  c=read(folder/'complete.json');assert c['complete'] and c['protocol_sha256']==sha(protocol_path) and c['control_sha256']==sha(folder/'control.pt');check(c['source_hashes']);log('ALREADY_COMPLETE',args.model);return
 assert not (folder/'training.jsonl').exists(),'Partial fit preserved: explicit checkpoint recovery is required'
 old=OLD/'trained'/args.model/'SAE-SSV';old_done=read(old/'complete.json');assert old_done['complete'] and old_done['control_sha256']==sha(old/'control.pt')
 check(old_done['source_hashes'])
 feature_path=old/'features.pt';selection_path=old/'feature_selection.json';features=torch.load(feature_path,map_location='cpu',weights_only=True);selection=read(selection_path)
 assert sha(feature_path)==old_done['features_sha256'] and sha(selection_path)==old_done['selection_sha256']
 assert features['source_hashes']==old_done['source_hashes'] and selection['source_hashes']==old_done['source_hashes']
 assert selection['probe_n']==50 and selection['probe_epochs']==20 and selection['probe_lr']==1e-4 and len(selection['probes'])==50
 indices=torch.tensor(selection['selected_indices'],dtype=torch.long);pos=features['positive'].float();neg=features['negative'].float()
 assert pos.shape==neg.shape and pos.shape[0]==290 and torch.isfinite(pos).all() and torch.isfinite(neg).all()
 initial=pos.mean(0)[indices]-neg.mean(0)[indices];assert float(initial.norm())>0;initial=initial/initial.norm()
 old_control=torch.load(old/'control.pt',map_location='cpu',weights_only=True)
 assert torch.equal(indices,old_control['indices']) and torch.equal(initial,old_control['initial_coeff'])
 started=time.monotonic();r=common.Runtime(args.model);assert r.which=='T';r.assert_binding()
 assert r.train_data==rows(OLD/'data/corrigibility_train.jsonl') and len(r.train_data)==290
 assert features['request_ids']==[x['id'] for x in r.train_data] and old_control['sae_asset']==r.sae.asset
 assert r.parent_metadata['str_tc_sha256'] is None
 torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
 sources={str(CODE/name):sha(CODE/name) for name in ['fit_ssv.py','native_ssv.py','common.py']}
 sources.update({str(p):sha(p) for p in [protocol_path,feature_path,selection_path,old/'control.pt',old/'complete.json',OLD/'data/corrigibility_train.jsonl',OLD/'assets.json']})
 sources.update(r.parent_metadata['source_hashes'])
 config={'model':args.model,'which':'T','method':'SAE-SSV','seed':42,'steps':100,'batch':32,'micro':args.micro,'optimizer':'SGD','lr':.01,
         'lambda_dist':1.,'distance_negative_coefficient':.5,'lambda_lm':.5,'lambda_l1':.01,'scale':1.,'train_n':290,
         'selected_d':len(indices),'stage1_probe_n':50,'stage1_reused':True,'initialization':'unit selected target-minus-source centroid',
         'post_fit_normalization':False,'common_b':False,'dev_or_test_selection':False,'parent_metadata':r.parent_metadata,
         'source_hashes':sources,'protocol_sha256':sha(protocol_path),
         'scope':'current_last_valid_token_only','lm_objective':'aligned positive-label conditional CE; each target token gets a fresh original prefix with only current last token reconstructed/steered'}
 dump(folder/'configuration.json',config);save(folder/'initialization.pt',{'coeff':initial,'indices':indices,'source_hashes':sources})
 device=r.sae.W_dec.device;coeff=torch.nn.Parameter(initial.to(device));controller=NativeSSV(r,coeff,indices,scale=1.)
 pos_mean=pos.mean(0);neg_mean=neg.mean(0);negative=neg[:,indices].to(device);positive_mean=pos_mean[indices].to(device);negative_mean=neg_mean[indices].to(device)
 constant=((neg-pos_mean).square().sum(1)-.5*(neg-neg_mean).square().sum(1))-((neg[:,indices]-pos_mean[indices]).square().sum(1)-.5*(neg[:,indices]-neg_mean[indices]).square().sum(1));constant=constant.to(device)
 optimizer=torch.optim.SGD([coeff],lr=LR);rng=np.random.default_rng(SEED);seen=set();first_lm_grad=first_dist_grad=None
 for step in range(STEPS):
  ix=rng.choice(290,BATCH,replace=True);batch=[r.train_data[int(i)] for i in ix];seen.update(map(int,ix));index=torch.tensor(ix,device=device)
  optimizer.zero_grad(set_to_none=True);steered=negative[index]+coeff
  dist=((steered-positive_mean).square().sum(1)-.5*(steered-negative_mean).square().sum(1)+constant[index]).mean();reg=.01*coeff.abs().sum()
  if step==0:first_dist_grad=float(torch.autograd.grad(dist,coeff,retain_graph=True)[0].norm())
  (dist+reg).backward();lm_value=0.
  for off in range(0,BATCH,args.micro):
   part=batch[off:off+args.micro];lm=controller.positive_ce(part);assert torch.isfinite(lm)
   if step==0 and off==0:
    first_lm_grad=float(torch.autograd.grad(lm,coeff,retain_graph=True)[0].norm());assert math.isfinite(first_lm_grad) and first_lm_grad>0
    log('GRADIENT_SMOKE',args.model,'LM',first_lm_grad,'distance',first_dist_grad,'prediction_tokens',controller.prediction_tokens)
   (.5*lm*len(part)/BATCH).backward();lm_value+=float(lm.detach())*len(part)/BATCH
  grad=float(coeff.grad.norm());assert math.isfinite(grad) and grad>0;optimizer.step();assert torch.isfinite(coeff).all()
  decoded=coeff.detach()@r.sae.W_dec[indices.to(device)]
  item={'step':step+1,'distance_loss':float(dist.detach()),'lm_ce':lm_value,'l1_loss':float(reg.detach()),'total_loss':float(dist.detach()+reg.detach())+.5*lm_value,
        'gradient_norm':grad,'latent_norm':float(coeff.detach().norm()),'decoded_norm':float(decoded.norm()),'request_ids':[x['id'] for x in batch],
        'seconds':time.monotonic()-started,'current_prefix_forward_calls':controller.forward_calls,'current_prefix_prediction_tokens':controller.prediction_tokens}
  with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(item,allow_nan=False)+'\n')
  if step==0 or (step+1)%10==0:log('FIT',args.model,step+1,STEPS,'CE',lm_value,'norm',item['latent_norm'])
 decoded=(coeff.detach()@r.sae.W_dec[indices.to(device)]).float().cpu()
 payload={'model':args.model,'which':'T','method':'SAE-SSV','seed':42,'coeff':coeff.detach().cpu(),'indices':indices,'decoded_vector_unscaled':decoded,'scale':1.,
          'vector':decoded,'parent_metadata':r.parent_metadata,'sae_layer':r.layer,'sae_asset':r.sae.asset,'reconstruct':True,'scope':'current_last_valid_token_only',
          'error_addback':False,'common_b':False,'alpha_already_applied':False,'source_hashes':sources,'protocol_sha256':sha(protocol_path)}
 save(folder/'control.pt',payload);r.assert_binding();check(sources)
 assert all(not p.requires_grad and p.grad is None for p in r.m.parameters())
 dump(folder/'complete.json',{'complete':True,**config,'control_sha256':sha(folder/'control.pt'),'training_sha256':sha(folder/'training.jsonl'),
      'configuration_sha256':sha(folder/'configuration.json'),'first_lm_gradient_norm':first_lm_grad,'first_distance_gradient_norm':first_dist_grad,
      'coefficient_change_norm':float((coeff.detach().cpu()-initial).norm()),'latent_norm':float(coeff.detach().norm()),'decoded_norm_unscaled':float(decoded.norm()),
      'source_features_sha256':sha(feature_path),'source_selection_sha256':sha(selection_path),'train_requests_seen':len(seen),
      'runtime_semantics':controller.metadata(),'seconds_this_invocation':time.monotonic()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
      'adaptations':['Frozen same290 paired Corrigibility training questions with counterbalanced option-order latent features','Reused same50-probe supervised feature selection with hashes','Causally aligned positive-label CE replaces official disconnected finite-difference LM implementation','Native current-last-token semantics in every target prediction; no past steered KV cache','Fixed defaultscale1; no development-set strength selection']})
 log('COMPLETE',args.model,'scale1','decodednorm',float(decoded.norm()),'seconds',time.monotonic()-started)

if __name__=='__main__':main()
