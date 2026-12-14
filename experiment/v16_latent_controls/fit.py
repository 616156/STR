import argparse
from latent import *
from pretrained_transcoder import Pair
from controls import teacher_batch,answer_nll
p=argparse.ArgumentParser();p.add_argument('--lr',type=float,required=True);a=p.parse_args();setup();start=time.time();t=tokenizer();m=load_model();pair=Pair(m,1);pair.install_independent();c=LatentControl(pair.tc);pack=torch.load(OUT/'directions/base.pt',weights_only=True);idx=pack['SSV_indices'].cuda();std=pack['SSV_std'].cuda();raw=pack['SSV_initial_raw'].cuda();raw=raw*(.1*pack['r_T'])/(raw@pair.tc.w_dec[idx]).norm();u=torch.nn.Parameter(raw/std);initial=u.detach().clone();dest=OUT/'directions'/f'SSV_lr{a.lr:g}';dest.mkdir(parents=True,exist_ok=True);data=rows(OUT/'data/pairs.jsonl');before=weight_hash(m);opt=torch.optim.AdamW([u],lr=a.lr,weight_decay=0);order=torch.randperm(len(data),generator=torch.Generator().manual_seed(42));logs=[]
@torch.no_grad()
def nll(value):
 vals=[]
 for off in range(0,16,4):
  ids,att,starts,mask=teacher_batch(t,data[off:off+4],max_length=2048);c.configure(idx,std*value,'clip',1);c.starts=starts;out=m(input_ids=ids,attention_mask=att,use_cache=False).logits;vals.append(float(answer_nll(out,ids,mask)))
 return sum(vals)/len(vals)
off_nll=nll(torch.zeros_like(u));initial_nll=nll(initial)
for step in range(200):
 opt.zero_grad();lossval=0.
 for micro in range(2):
  rs=[data[int(order[(step*8+micro*4+j)%len(data)])] for j in range(4)];ids,att,starts,mask=teacher_batch(t,rs,max_length=2048);c.configure(idx,std*u,'clip',1);c.starts=starts;out=m(input_ids=ids,attention_mask=att,use_cache=False).logits;loss=answer_nll(out,ids,mask)/2;loss.backward();lossval+=float(loss.detach());del out,loss,ids,att,mask
 assert u.grad is not None and torch.isfinite(u.grad).all();gn=float(u.grad.norm());assert all(p.grad is None for p in m.parameters());nz=int((u.grad!=0).sum());torch.nn.utils.clip_grad_norm_([u],1.);opt.step();rec={'step':step+1,'nll':lossval,'grad_norm':gn,'nonzero_grad_coordinates':nz,'decoded_norm':float(((std*u)@pair.tc.w_dec[idx]).norm().detach())};append(dest/'train_log.jsonl',rec)
 if step%10==0:log(rec)
 if (step+1)%50==0:torch.save((std*u).detach().cpu(),dest/f'SSV_step{step+1}.pt')
final_nll=nll(u);after=weight_hash(m);assert before==after
pack['SSV']={'indices':idx.cpu(),'values':(std*u).detach().cpu()};torch.save(pack,dest/'directions.pt');dump(dest/'metadata.json',{'lr':a.lr,'positive_NLL':{'off':off_nll,'initial':initial_nll,'final':final_nll},'weight_hash_before':before,'weight_hash_after':after,'trainable_parameters':64,'steps':200,'seconds':time.time()-start,'peak_memory_gb':torch.cuda.max_memory_allocated()/1e9,'supervision':'positive response CE only','operation':'clip','seed':42});log('fit complete')
