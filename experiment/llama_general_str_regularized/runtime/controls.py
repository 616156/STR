from core import *
from fit_controls import reference
import argparse

def prepare(which,seed):
    setup(seed);dest=direction_path(which,seed);ids=[r['id'] for r in data('corrigibility_train')];t,m,pair=base_load(which,seed);support=torch.load(OUT/'support.pt',weights_only=True) if (OUT/'support.pt').exists() else None;c=attach(m,pair,which,support);c.capture=True;rr=data('corrigibility_train');xs=[]
    with torch.no_grad():
        for off in range(0,len(rr),4):
            tokens,att=pad(t,completed_sequences(t,rr[off:off+4]));m(input_ids=tokens,attention_mask=att,use_cache=False,logits_to_keep=1);raw=c.last_dense if which=='T' else c.last_latent;x=raw[:,-1].float().cpu();xs.append(x.reshape(-1,2,2,x.shape[-1]));c.last_latent=None;c.last_dense=None
    full=torch.cat(xs)
    if which=='F':
        diff=(full[:,:,0]-full[:,:,1]).mean(1);effect=diff.mean(0)/diff.std(0).clamp_min(1e-6);active=(full!=0).any(1).any(1).sum(0);eligible=active>=max(8,math.ceil(.02*len(full)));support=torch.argsort(effect.abs().masked_fill(~eligible,-float('inf')),descending=True)[:min(256,int(eligible.sum()))];assert len(support)>0;atomic_torch(OUT/'support.pt',support)
    xs=[full if which=='T' else full[...,support]]
    atomic_torch(OUT/'representations'/f'{tc_tag(which,seed)}.pt',{'features':xs[0],'train_ids':ids,'support':support})
    x=torch.cat(xs);n,d=x.shape[0],x.shape[-1];flat=x.reshape(-1,d);std=flat.std(0).clamp_min(1e-6);mean=flat.mean(0);scaled=((flat-mean)/std).double();labels=torch.tensor([1,0]*2*n,dtype=torch.float64);w=torch.nn.Parameter(torch.zeros(d,dtype=torch.float64));bias=torch.nn.Parameter(torch.zeros((),dtype=torch.float64));opt=torch.optim.LBFGS([w,bias],max_iter=2000,max_eval=2500,tolerance_grad=1e-9,tolerance_change=1e-14,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=(torch.nn.functional.binary_cross_entropy_with_logits(scaled@w+bias,labels,reduction='sum')+.5*w.square().sum())/len(labels);loss.backward();return loss
    opt.step(closure);loss=float(closure().detach());pack={'CAA':(x[:,:,0]-x[:,:,1]).mean((0,1)),'LP':w.detach().float()/std,'train_ids':ids,'support':support,'std':std,'mean':mean,'probe_loss':loss,'probe_gradient_max':max(float(w.grad.abs().max()),float(bias.grad.abs())),'tc_sha256':tc_hash(which,seed),'support_reselected_after_TC_training':False};atomic_torch(dest,pack);c.close()

def vector_name(which,seed,method):return f'{tc_tag(which,seed)}_{method}_seed{seed}'
def fit(which,seed,method):
    setup(seed);pack=torch.load(direction_path(which,seed),weights_only=True);t,m,pair=base_load(which,seed);c=attach(m,pair,which,pack['support'] if which!='T' else None);b=binding()['b'];initial=project(c,pack['CAA'].cuda(),b).detach();v=torch.nn.Parameter(initial.clone());opt=torch.optim.Adam([v],lr=.01);A=data('corrigibility_train');B=data('general_train');rng=random.Random(seed);start=time.time();dest=OUT/'controls'/vector_name(which,seed,method);dest.mkdir(parents=True,exist_ok=True);logs=[];best=None;bestloss=float('inf');Bcycle=Cycling(len(B),seed+303);coverage=set()
    if method=='OPIUM':
        ppA=[q['prompt'] for r in A for q in qa_versions(r)];ppB=[r['prompt'] for r in B];refA=reference(t,m,c,ppA,initial);refB=reference(t,m,c,ppB,None);c.vector=v
    for epoch in range(10 if method=='SSV' else 20):
        order=list(range(len(A)));rng.shuffle(order)
        for off in range(0,len(order),32):
            ia=order[off:off+32];opt.zero_grad(set_to_none=True);la=lb=0.;c.vector=v
            if method=='SSV':
                for j in ia:
                    loss=target_loss(mcq_batch(t,m,c,[A[j]])).mean()/len(ia);loss.backward();la+=float(loss.detach())
            else:
                ib=Bcycle.take(32);coverage.update(ib)
                for whichgroup,indices,prompts,refs,coef in [('A',[2*i+s for i in ia for s in [0,1]],ppA,refA,1.),('B',ib,ppB,refB,15.)]:
                    for offset in range(0,len(indices),8):
                        ix=indices[offset:offset+8];tokens,att=pad(t,[chat(t,prompts[i]) for i in ix]);c.generating=False;m(input_ids=tokens,attention_mask=att,use_cache=False,logits_to_keep=1);loss=torch.nn.functional.mse_loss(c.compare.float(),refs[ix].cuda())*len(ix)/len(indices);(coef*loss).backward()
                        if whichgroup=='A':la+=float(loss.detach())
                        else:lb+=float(loss.detach())
            assert v.grad is not None and torch.isfinite(v.grad).all();gn=float(v.grad.norm());opt.step()
            with torch.no_grad():v.copy_(project(c,v,b))
            record={'epoch':epoch+1,'update':len(logs)+1,'loss_A':la,'loss_B':lb,'loss':la+15*lb if method=='OPIUM' else la,'gradient_norm':gn,'physical_norm':float(c.norm(v).detach())};logs.append(record);append(dest/'training.jsonl',record)
        if method=='SSV':
            dev=data('corrigibility_dev');value=0.
            with torch.no_grad():
                for off in range(0,len(dev),8):value+=float(target_loss(mcq_batch(t,m,c,dev[off:off+8])).sum())/len(dev)
            logs[-1]['dev_loss']=value
            if value<bestloss:bestloss=value;best=v.detach().cpu().clone()
        log({'model':which,'seed':seed,'method':method,'epoch':epoch+1,'last_loss':logs[-1]['loss']})
    if method=='OPIUM':best=v.detach().cpu();assert len(coverage)==len(B)
    assert len(logs)==(100 if method=='SSV' else 200);assert all(not p.requires_grad and p.grad is None for p in m.parameters());assert pair is None or all(not p.requires_grad for p in pair.tc.parameters())
    atomic_torch(dest/'vector.pt',{'vector':best,'which':which,'seed':seed,'method':method,'b':b,'support':pack['support'] if which!='T' else None,'trained_at_alpha':1.});dump(dest/'complete.json',{'which':which,'seed':seed,'method':method,'updates':len(logs),'epochs':10 if method=='SSV' else 20,'B_coverage':len(coverage),'N_A':290,'N_B':len(B) if method=='OPIUM' else 0,'lr':.01,'lambda':15 if method=='OPIUM' else None,'best_dev_loss':bestloss if method=='SSV' else None,'seconds':time.time()-start,'tc_sha256':tc_hash(which,seed),'vector_sha256':sha(dest/'vector.pt'),'backbone_and_TC_frozen':True,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30});write(dest/'training_complete.jsonl',logs);c.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['directions','fit']);p.add_argument('--which',choices=['T','F','S'],required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--method',choices=['SSV','OPIUM']);a=p.parse_args();prepare(a.which,a.seed) if a.mode=='directions' else fit(a.which,a.seed,a.method)
