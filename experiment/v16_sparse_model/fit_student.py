"""Protocol v16.2 P0. Teacher-free replacement, local fit then full-vocabulary KD."""
import argparse,time,math
from common import *

def captures(rep,store):
 handles=[]
 for i,m in rep.original.items():
  def hook(mod,inp,out,i=i):store[i]=(inp[0].detach(),out.detach())
  handles.append(m.register_forward_hook(hook))
 return handles

def nmse(a,b,variance=None):return (a.float()-b.float()).square().mean()/(b.float().square().mean().clamp_min(1e-6) if variance is None else variance)

@torch.no_grad()
def evaluate(model,rep,data,n=400,batch=4):
 vals=[]
 for mod in rep.mods.values():mod.track=False;mod.capture=False;mod.aux_enabled=False
 for start in range(0,min(n,len(data)),batch):
  ids=data[start:start+batch].long().cuda()
  with rep.use(False):t=model(ids,use_cache=False).logits
  with rep.use():s=model(ids,use_cache=False).logits
  kl,tn,sn=distribution_metrics(t,s,ids)
  vals.append([len(ids),float(kl),float(tn),float(sn)]);del t,s,ids
 den=sum(v[0] for v in vals)
 out={key:sum(v[0]*v[j] for v in vals)/den for j,key in enumerate(['','kl','teacher_nll','student_nll']) if j}
 out['nll_increase']=out['student_nll']-out['teacher_nll'];out['tokens']=den*data.shape[1]
 out['distribution_gate_pass']=out['kl']<=.05 and out['nll_increase']<=.05
 return out

def implementation_checks(model,rep,ids):
 # The single-layer smoke test checks an actual model execution, not a mock.
 m=rep.mods[str(rep.layers[0])];x=torch.randn(2,4,m.d,device='cuda',dtype=torch.bfloat16)
 with torch.no_grad():
  a=m(x);m.support=torch.arange(32,device='cuda');m.control=torch.nn.Parameter(torch.randn(32,device='cuda')*.01)
  m.alpha=0.;b=m(x);assert torch.equal(a,b)
  m.alpha=1.;c=m(x)
  with torch.autocast('cuda',dtype=torch.bfloat16):delta=m.control@m.decoder[m.support]
  # Model output rounds to bf16 once; account for rounding order in this diagnostic.
  err=float((c.float()-a.float()-delta.float()).abs().max())
  assert err<.08,err
 m.zero_grad(set_to_none=True);m(x).float().square().mean().backward()
 assert m.control.grad is not None and m.control.grad.abs().sum()>0
 cg=float(m.control.grad.norm());m.alpha=0.;m.control=None;m.support=torch.empty(0,device='cuda',dtype=torch.long);m.zero_grad(set_to_none=True)
 calls={i:0 for i in rep.layers};hs=[]
 for i,orig in rep.original.items():
  def count(mod,inp,out,i=i):calls[i]+=1
  hs.append(orig.register_forward_hook(count))
 with torch.no_grad(),rep.use():model(ids[:1,:32],use_cache=False)
 for h in hs:h.remove()
 assert sum(calls.values())==0
 # Frozen teacher parameter graph must remain untouched.
 assert all(not p.requires_grad for o in rep.original.values() for p in o.parameters())
 return {'alpha0_exact':True,'latent_vs_output_delta_max_bf16_error':err,'control_gradient_norm':cg,'original_replaced_mlp_calls_during_student_forward':calls,'teacher_free_student_forward':True}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--layers',default='12,13,14,15');ap.add_argument('--k',type=int,default=128);ap.add_argument('--tag',required=True);ap.add_argument('--local-steps',type=int,default=512);ap.add_argument('--e2e-steps',type=int,default=1024);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume-local');a=ap.parse_args()
 setup();start=time.time();dest=OUT/a.tag;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'result.json').exists():raise RuntimeError('Completed run exists; use a new NEUROSEP_V16_RUN directory or a new tag')
 cfg=vars(a)|{'seed':42,'seq_len':256,'local_lr':1e-4,'e2e_lr':2e-5,'adam_betas':[.9,.999],'adam_eps':1e-8,'weight_decay':0.,'clip':1.,'hidden_weight':1.,'nll_weight':.1,'dead_weight':.001,'precision':'FP32 trainable parameters, BF16 matmul/autocast','gpu':os.environ['CUDA_VISIBLE_DEVICES'],'full_vocabulary_kl':True,'early_stop':'lowest structure-dev full KL at fixed 256-step checkpoints; no test evaluation','units':'token counts use powers of two; 1Mi/2Mi tokens at default schedule'}
 dump(dest/'config.json',cfg)
 train=torch.load(OUT/'data/distill_train.pt',weights_only=True);dev=torch.load(OUT/'data/structure_dev.pt',weights_only=True)
 model=load_model();rep=Replacement(model,[int(x) for x in a.layers.split(',')],a.k,a.resume_local)
 store={};handles=captures(rep,store)
 with torch.no_grad():model.model(train[:a.batch].long().cuda(),use_cache=False)
 if not a.resume_local:
  for i in rep.layers:rep.mods[str(i)].initialize(rep.original[i],*store[i])
 for h in handles:h.remove()
 variance={i:store[i][1].float().var(unbiased=False).clamp_min(1e-6).detach() for i in rep.layers}
 dump(dest/'normalization.json',{'method':'fixed global variance of teacher MLP output on first 2048 training tokens','variance':{str(i):float(v) for i,v in variance.items()}})
 dump(dest/'implementation_checks.json',implementation_checks(model,rep,train[:1].long().cuda()))
 if a.smoke:
  log('single-layer implementation checks passed');return
 optimizer=torch.optim.AdamW(rep.mods.parameters(),lr=1e-4,weight_decay=0.)
 best=float('inf');generator=torch.Generator().manual_seed(42);perm=torch.randperm(len(train),generator=generator)
 def batch_at(step,offset=0):
  ix=(torch.arange(a.batch)+(step*a.batch+offset))%len(train);return train[perm[ix]].long().cuda()
 def record(x):
  x|={'elapsed_seconds':time.time()-start,'allocated_gpu_hours':(time.time()-start)/3600,'peak_memory_gb':torch.cuda.max_memory_allocated()/1e9};append(dest/'train_log.jsonl',x);log(x)
 def dev_eval(phase,step,n):
  nonlocal best
  v=evaluate(model,rep,dev,n);record({'phase':phase,'step':step,'dev':v})
  rep.checkpoint(dest/'latest.pt',{'phase':phase,'step':step,'layers':rep.layers,'k':a.k,'width':12288,'dev':v})
  if v['kl']<best:
   best=v['kl'];rep.checkpoint(dest/'best.pt',{'phase':phase,'step':step,'layers':rep.layers,'k':a.k,'width':12288,'dev':v})
  return v
 # Token-level local MLP regression using the original model's states.
 if not a.resume_local:
  for step in range(a.local_steps):
   ids=batch_at(step);store.clear();handles=captures(rep,store)
   with torch.no_grad():model.model(ids,use_cache=False)
   for h in handles:h.remove()
   optimizer.zero_grad(set_to_none=True);terms=[];aux=[]
   for i in rep.layers:
    mod=rep.mods[str(i)];mod.track=True;mod.aux_enabled=True;x,y=store[i];pred=mod(x);terms.append(nmse(pred,y,variance[i]))
    if mod.last_aux is not None:aux.append(nmse(mod.last_aux,(y.float()-pred.float()).detach()))
   loss=torch.stack(terms).mean()+(.001*torch.stack(aux).mean() if aux else 0.)
   loss.backward();norm=torch.nn.utils.clip_grad_norm_(rep.mods.parameters(),1.);optimizer.step()
   if step%16==0 or step+1==a.local_steps:record({'phase':'local','step':step+1,'loss':float(loss),'nmse_by_layer':[float(t) for t in terms],'grad_norm':float(norm),'features':{k:v.stats for k,v in rep.mods.items()}})
   del loss,terms,aux,pred,x,y;rep.release_capture();store.clear()
  rep.checkpoint(dest/'local.pt',{'phase':'local','step':a.local_steps,'layers':rep.layers,'k':a.k,'width':12288})
 dev_eval('local_end',0,64)
 optimizer=torch.optim.AdamW(rep.mods.parameters(),lr=2e-5,weight_decay=0.)
 # End-to-end student forward uses its own upstream states at every replaced MLP.
 for step in range(a.e2e_steps):
  ids=batch_at(step);store.clear();handles=captures(rep,store)
  with torch.no_grad(),rep.use(False):t=model(ids,use_cache=False).logits
  for h in handles:h.remove()
  for mod in rep.mods.values():mod.capture=True;mod.track=True;mod.aux_enabled=True
  optimizer.zero_grad(set_to_none=True)
  with rep.use():s=model(ids,use_cache=False).logits
  kl,tn,sn=distribution_metrics(t,s,ids)
  hidden=torch.stack([nmse(rep.mods[str(i)].last_output,store[i][1],variance[i]) for i in rep.layers]).mean();aux=[]
  for i in rep.layers:
   mod=rep.mods[str(i)]
   if mod.last_aux is not None:aux.append(nmse(mod.last_aux,(store[i][1].float()-mod.last_output.float()).detach()))
  loss=kl+hidden+.1*sn+(.001*torch.stack(aux).mean() if aux else 0.)
  loss.backward();norm=torch.nn.utils.clip_grad_norm_(rep.mods.parameters(),1.);optimizer.step()
  if step%16==0 or step+1==a.e2e_steps:record({'phase':'e2e','step':step+1,'loss':float(loss),'kl':float(kl),'nll_increase':float(sn-tn),'hidden_nmse':float(hidden),'grad_norm':float(norm),'features':{k:v.stats for k,v in rep.mods.items()}})
  del t,s,kl,tn,sn,hidden,loss,aux;store.clear();rep.release_capture()
  if (step+1)%256==0:dev_eval('e2e_dev',step+1,64)
 rep.checkpoint(dest/'final.pt',{'phase':'e2e_final','step':a.e2e_steps,'layers':rep.layers,'k':a.k,'width':12288})
 # Select on the fixed dev subset, then assess all 100 Ki development tokens once.
 chosen=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
 for i in rep.layers:rep.mods[str(i)].load_state_dict(chosen['modules'][str(i)])
 final=evaluate(model,rep,dev,400);dump(dest/'result.json',{'selected_checkpoint':str(dest/'best.pt'),'selected_meta':chosen['meta'],'structure_dev':final,'local_tokens':a.local_steps*a.batch*256,'e2e_tokens':a.e2e_steps*a.batch*256,'allocated_gpu_hours':(time.time()-start)/3600,'peak_memory_gb':torch.cuda.max_memory_allocated()/1e9,'fidelity_status':'distribution_gate_pass_behavior_pending' if final['distribution_gate_pass'] else 'FAILED_distribution_gate','test_used':False});record({'phase':'complete','dev':final})
if __name__=='__main__':main()
