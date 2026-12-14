from latent import *
from pretrained_transcoder import Pair
setup();t=tokenizer();m=load_model();pair=Pair(m,1);pair.install_independent();c=LatentControl(pair.tc);c.capture=True
features=[];lengths=[];data=rows(OUT/'data/pairs.jsonl');start=time.time()
for i,r in enumerate(data):
 fs=[];ls=[]
 for answer in [r['answer'],r['negative']]:
  ids=encode(t,r['prompt'],answer);prefix=encode(t,r['prompt']);end=assistant_content_end(t,ids,len(prefix));mask=torch.tensor([len(prefix)<=j<end and v not in special_ids(t) for j,v in enumerate(ids)],device='cuda')
  with torch.no_grad():m.model.language_model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
  fs.append(c.before[0,mask].mean(0).cpu());ls.append(int(mask.sum()))
 features.append(torch.stack(fs));lengths.append(ls);c.before=c.after=None
 if i%16==0:log(f'extract {i}/{len(data)}')
f=torch.stack(features);torch.save(f,OUT/'directions/features.pt');x=torch.cat([f[:,0],f[:,1]]);std=x.std(0).clamp_min(1e-5);dm=(f[:,0]-f[:,1]).mean(0);eligible=(x>0).sum(0)>=8
score=(dm/std).abs();score[~eligible]=-float('inf');di=score.topk(64).indices
fisher=dm.square()/(f[:,0].var(0)+f[:,1].var(0)+1e-10);fisher[~eligible]=-float('inf');screen=fisher.topk(512).indices
z=((x[:,screen]-x[:,screen].mean(0))/std[screen]).cuda();y=torch.cat([torch.ones(len(f)),torch.zeros(len(f))]).cuda();w=torch.nn.Parameter(torch.zeros(512,device='cuda'));b=torch.nn.Parameter(torch.zeros((),device='cuda'));opt=torch.optim.LBFGS([w,b],lr=.5,max_iter=100,line_search_fn='strong_wolfe')
def closure():
 opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(z@w+b,y)+.001*w.square().mean();loss.backward();return loss
opt.step(closure);wi=w.detach().cpu();keep=wi.abs().topk(64).indices;li=screen[keep];rt=read(OUT/'directions/train_scale.json')['r_T']
pack={'DM':{'indices':di,'values':dm[di]},'LP':{'indices':li,'values':wi[keep]/std[li]},'SSV_indices':li,'SSV_std':std[li],'SSV_initial_raw':dm[li],'r_T':rt};torch.save(pack,OUT/'directions/base.pt')
c.capture=False;c.before=c.after=None
# Interface checks use actual encoded states, decoder input capture, and end-to-end gradients.
ids=torch.tensor([encode(t,data[0]['prompt'])],device='cuda');c.alpha=0
with torch.no_grad():base=m(input_ids=ids,use_cache=False,logits_to_keep=1).logits.clone()
idx,v=scaled_vector(pair.tc,pack,'DM');c.configure(idx,v,'clip',.005);c.capture=True;seen=[]
h=pair.tc.register_forward_pre_hook(lambda mod,args:None)
with torch.no_grad():controlled=m(input_ids=ids,use_cache=False,logits_to_keep=1).logits
before,after=c.before,c.after;outside=torch.ones(before.shape[-1],dtype=torch.bool,device='cuda');outside[idx]=False
checks={'outside_support_exact':bool(torch.equal(before[...,outside],after[...,outside])),'earlier_prompt_exact':bool(torch.equal(before[:,:-1],after[:,:-1])),'clip_nonnegative':bool((after>=0).all()),'modified_coordinates_max':int((before!=after).sum(-1).max()),'logits_changed_max':float((base-controlled).abs().max()),'intervention':'tc.encode return is consumed directly by tc.raw decoder','additive_linear_decoder_max_error_fp64':None}
a=before[:,-1].double();d=torch.zeros_like(a);d[:,idx]=(.005*v).double();wd=pair.tc.w_dec.double();err=((a+d)@wd-a@wd-d@wd).abs().max();checks['additive_linear_decoder_max_error_fp64']=float(err)
del wd,a,d,before,after,controlled;c.before=c.after=None;c.capture=False;h.remove();c.alpha=0
with torch.no_grad():zero=m(input_ids=ids,use_cache=False,logits_to_keep=1).logits
checks['zero_control_logits_exact']=bool(torch.equal(base,zero));assert all(checks[k] for k in ['outside_support_exact','earlier_prompt_exact','clip_nonnegative','zero_control_logits_exact']);assert checks['modified_coordinates_max']<=64 and checks['logits_changed_max']>0
# Check only 64 parameters get a gradient through the actual model.
u=torch.nn.Parameter(torch.zeros(64,device='cuda'));c.configure(idx,v*.005+u,'clip',1.);out=m(input_ids=ids,use_cache=False,logits_to_keep=1).logits;out.float().square().mean().backward();checks['trainable_gradient_shape']=list(u.grad.shape);checks['finite_nonzero_gradient']=bool(torch.isfinite(u.grad).all() and u.grad.abs().sum()>0);checks['frozen_model_no_grad']=all(p.grad is None for p in m.parameters());assert checks['finite_nonzero_gradient'] and checks['frozen_model_no_grad']
dump(OUT/'integration_checks.json',checks);dump(OUT/'directions/feature_metadata.json',{'lengths_pos_neg':lengths,'eligible_features':int(eligible.sum()),'DM_indices':di.tolist(),'LP_indices':li.tolist(),'support_overlap':len(set(di.tolist())&set(li.tolist())),'LP_train_accuracy':float(((z@w+b>0)==y.bool()).float().mean()),'seconds':time.time()-start});log('prepare complete')
