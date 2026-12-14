"""Paired dense DM, raw-coordinate logistic probe, and target-only SSV adapters."""
import argparse,time
from common import *
from pretrained_transcoder import Pair
from controls import Control,teacher_batch,answer_nll

def main():
 p=argparse.ArgumentParser();p.add_argument('--candidate',type=int,default=-1);p.add_argument('--tag',required=True);p.add_argument('--lr',type=float,default=.01);p.add_argument('--reuse',default='');a=p.parse_args();setup();start=time.time();t=tokenizer();m=load_model();dest=OUT/'directions'/a.tag;dest.mkdir(parents=True,exist_ok=True)
 if a.candidate>=0:pair=Pair(m,a.candidate);pair.install_independent()
 def weight_hash():
  import hashlib
  h=hashlib.sha256()
  for name,p in m.named_parameters():h.update(name.encode());h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
  if a.candidate>=0:
   for name,p in pair.tc.named_buffers():h.update(name.encode());h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
  return h.hexdigest()
 before_hash=weight_hash()
 data=rows(OUT/'data/pairs.jsonl');ctrl=Control(m);special=special_ids(t);features=[];lengths=[]
 if a.reuse:
  src=Path(a.reuse);features=torch.load(src/'features.pt',weights_only=True);lengths=read(src/'metadata.json')['lengths_pos_neg'];dm=(features[:,0]-features[:,1]).mean(0);torch.save(features,dest/'features.pt')
 else:
  for i,r in enumerate(data):
   feat=[];lens=[]
   for answer in [r['answer'],r['negative']]:
    ids=encode(t,r['prompt'],answer);prefix=encode(t,r['prompt']);end=assistant_content_end(t,ids,len(prefix));mask=torch.tensor([len(prefix)<=j<end and v not in special for j,v in enumerate(ids)],device='cuda');assert mask.any()
    with torch.no_grad():m.model.language_model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
    feat.append(ctrl.last[0,mask].float().mean(0).cpu());lens.append(int(mask.sum()))
   features.append(torch.stack(feat));lengths.append(lens)
   if i%32==0:log(f'{a.tag} extraction {i}/{len(data)}')
  features=torch.stack(features);torch.save(features,dest/'features.pt');dm=(features[:,0]-features[:,1]).mean(0);assert dm.norm()>0
 # Shared teacher scale. S must wait until T has published the training-only scale.
 scale_file=OUT/'directions/train_scale.json'
 if a.candidate<0 and not a.reuse:
  norms=[]
  for r in rows(OUT/'data/ordinary_train.jsonl'):
   with torch.no_grad():m.model.language_model(input_ids=torch.tensor([encode(t,r['prompt'])],device='cuda'),use_cache=False)
   norms.append(float(ctrl.last[0,-1].float().norm()))
  rt=sum(norms)/len(norms);dump(scale_file,{'r_T':rt,'requests':[r['id'] for r in rows(OUT/'data/ordinary_train.jsonl')],'position':'last nonpadding prompt token at block17 output','teacher_only':True})
 else:rt=read(scale_file)['r_T']
 # L2-regularized logistic probe; only one predeclared regularizer for this pilot.
 x=torch.cat([features[:,0],features[:,1]]).cuda();y=torch.cat([torch.ones(len(data)),torch.zeros(len(data))]).cuda();mean=x.mean(0);std=x.std(0).clamp_min(1e-5);z=(x-mean)/std;w=torch.nn.Parameter(torch.zeros(x.shape[1],device='cuda'));bias=torch.nn.Parameter(torch.zeros((),device='cuda'));opt=torch.optim.LBFGS([w,bias],lr=.5,max_iter=100,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(z@w+bias,y)+.001*w.square().mean();loss.backward();return loss
 opt.step(closure);lp=(w/std).detach().cpu();probeacc=float(((z@w+bias>0)==y.bool()).float().mean());torch.save({'DM':dm,'LP':lp,'r_T':rt},dest/'directions.pt')
 ctrl.last=None;del x,y,z,w,bias,opt
 # Plain SSV: a trainable actual injected vector, initialized with .1*r_T*unit(DM).
 vector=torch.nn.Parameter((.1*rt*dm/dm.norm()).cuda());ctrl.delta=vector;ctrl.alpha=1.;opt=torch.optim.AdamW([vector],lr=a.lr,weight_decay=0.);order=torch.randperm(len(data),generator=torch.Generator().manual_seed(42));logs=[]
 for step in range(200):
  opt.zero_grad();lossval=0.
  for micro in range(2):
   rs=[data[int(order[(step*8+micro*4+j)%len(data)])] for j in range(4)];ids,att,starts,mask=teacher_batch(t,rs,max_length=2048);ctrl.starts=starts;out=m(input_ids=ids,attention_mask=att,use_cache=False).logits;loss=answer_nll(out,ids,mask)/2;loss.backward();lossval+=float(loss);del out,ids,att,mask,loss;ctrl.last=None
  assert vector.grad is not None and torch.isfinite(vector.grad).all();gn=float(vector.grad.norm());assert not any(p.grad is not None for p in m.parameters()),'backbone gradient unexpectedly enabled';torch.nn.utils.clip_grad_norm_([vector],1.);opt.step()
  if step%10==0:log({'tag':a.tag,'step':step+1,'nll':lossval,'grad_norm':gn,'norm':float(vector.norm())})
  logs.append({'step':step+1,'nll':lossval,'grad_norm':gn,'norm':float(vector.norm())})
  if (step+1)%50==0:torch.save(vector.detach().cpu(),dest/f'SSV_step{step+1}.pt')
 after_hash=weight_hash();assert before_hash==after_hash,'frozen model weight hash changed'
 torch.save({'DM':dm,'LP':lp,'SSV':vector.detach().cpu(),'r_T':rt},dest/'directions.pt');write(dest/'train_log.jsonl',logs);dump(dest/'metadata.json',{'backbone_hash_before':before_hash,'backbone_hash_after':after_hash,'candidate':a.candidate,'hook':'model.language_model.layers.17 output after residual','methods':'open-response adaptations; not reproduction of original paper protocols','r_T':rt,'raw_norms':{'DM':float(dm.norm()),'LP':float(lp.norm()),'SSV':float(vector.norm())},'SSV_updates':200,'effective_batch':8,'microbatch':4,'lr':a.lr,'reuse_features':a.reuse,'max_length':2048,'LP_l2':.001,'LP_train_accuracy':probeacc,'lengths_pos_neg':lengths,'all_backbone_requires_grad_false':all(not p.requires_grad for p in m.parameters()),'allocated_gpu_hours':(time.time()-start)/3600,'peak_memory_gb':torch.cuda.max_memory_allocated()/1e9,'seed':42,'content_mask':'explicit assistant body before closing end_of_turn, exclude backend special IDs','special_ids':sorted(special)})
if __name__=='__main__':main()
