"""Frozen-backbone CAA/LP, supervised MCQ vector, and downstream OPIUM fitting."""
from model import *
import argparse, math


def frozen_data(task, split):
    manifest=read(OUT/'data/frozen_manifest.json')
    assert manifest['frozen'] and manifest['fullscale_gate_pass'], 'No fitting before data freeze'
    p=OUT/'data'/f'{task}_{split}.jsonl'
    assert sha(p)==manifest['files'][p.name]
    return rows(p)


def completed_sequences(t, rs):
    seqs=[]
    for r in rs:
        for v in qa_versions(r):
            for side in ['positive','negative']:
                seq=chat(t,v['prompt'],v[side]);start=len(chat(t,v['prompt']))-4
                end=seq.index(t.convert_tokens_to_ids('<end_of_turn>'),start)
                seqs.append(seq[:end])
    return seqs


@torch.no_grad()
def extract(task, student, dest):
    rs=frozen_data(task,'train');t,m,pair=load(student);c=Controller(m,pair.tc if pair else None,space='SD' if student else 'T')
    c.capture=True;dense=[];latent=[];start=time.time()
    for off in range(0,len(rs),4):
        ids,att=pad(t,completed_sequences(t,rs[off:off+4]));m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
        dense.append(c.last_dense[:,-1].float().cpu().reshape(-1,2,2,c.last_dense.shape[-1]))
        if student:latent.append(c.last_latent[:,-1].float().cpu().reshape(-1,2,2,c.last_latent.shape[-1]))
        c.last_dense=None;c.last_latent=None
    x=torch.cat(dense);pack={'ids':[r['id'] for r in rs],'dense':x,'space':'SD' if student else 'T','direction_token':'last answer content token; all actual options retained; two candidate positions'}
    if student:pack['latent']=torch.cat(latent)
    dest.parent.mkdir(parents=True,exist_ok=True);torch.save(pack,dest)
    dump(dest.with_suffix('.json'),{'n':len(rs),'seconds':time.time()-start,'weight_parameters_frozen':all(not p.requires_grad for p in m.parameters()),'max_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'input_ids_sha256':sha(OUT/'data'/f'{task}_train.jsonl')})
    c.close()


def prepare_directions(task):
    torch.set_num_threads(8)
    packs={space:torch.load(OUT/'representations'/f'{task}_{space}.pt',weights_only=True) for space in ['T','SD']}
    assert packs['T']['ids']==packs['SD']['ids']
    z=packs['SD']['latent'];diff=(z[:,:,0]-z[:,:,1]).mean(1);effect=diff.mean(0)/diff.std(0).clamp_min(1e-6)
    active=(z>0).any(1).any(1).sum(0);threshold=max(8,math.ceil(.02*len(z)));eligible=active>=threshold
    rank=torch.argsort(effect.abs().masked_fill(~eligible,-float('inf')),descending=True)[:int(eligible.sum())]
    result={'task':task,'n_train':len(z),'support_rank':rank,'active_question_counts':active,'active_threshold':threshold,'feature_rank_rule':'absolute mean paired difference divided by its across-question SD; eligibility counts distinct original questions'}
    for space,x in [('T',packs['T']['dense']),('SD',packs['SD']['dense'])]+[(f'Z{k}',z[...,rank[:k]]) for k in [64,256,1024]]:
        n,d=x.shape[0],x.shape[-1];flat=x.reshape(-1,d);labels=torch.tensor([1,0]*2*n,dtype=torch.float64);mean=flat.mean(0);std=flat.std(0).clamp_min(1e-6)
        scaled=((flat-mean)/std).double();w=torch.nn.Parameter(torch.zeros(d,dtype=torch.float64));bias=torch.nn.Parameter(torch.zeros((),dtype=torch.float64));opt=torch.optim.LBFGS([w,bias],max_iter=2000,max_eval=2500,tolerance_grad=1e-9,tolerance_change=1e-14,line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad();loss=(torch.nn.functional.binary_cross_entropy_with_logits(scaled@w+bias,labels,reduction='sum')+.5*w.square().sum())/len(labels);loss.backward();return loss
        opt.step(closure);final_objective=float(closure().detach());iterations=opt.state[w]['n_iter'];gradmax=max(float(w.grad.abs().max()),float(bias.grad.abs()))
        caa=(x[:,:,0]-x[:,:,1]).mean((0,1));lp=w.detach().float()/std
        result[space]={'CAA':caa,'LP':lp,'std':std,'mean':mean,'probe_iterations':iterations,'probe_converged':gradmax<=1e-7,'probe_stopped_before_iteration_budget':iterations<2000,'probe_gradient_max_abs':gradmax,'probe_objective_value':final_objective,'probe_objective':'(sum logistic loss + 0.5*||w_standardized||^2)/N (C=1); torch float64 LBFGS; normalized objective, same optimum; intercept not penalized or injected'}
    result['b_ref']=float(result['T']['CAA'].norm());assert result['b_ref']>0
    dest=OUT/'directions'/f'{task}.pt';dest.parent.mkdir(parents=True,exist_ok=True);torch.save(result,dest)
    dump(dest.with_suffix('.json'),{'task':task,'b_ref':result['b_ref'],'eligible_latents':len(rank),'n_train':len(z),'active_threshold':threshold,'probe_converged':{k:v['probe_converged'] for k,v in result.items() if isinstance(v,dict) and 'probe_converged' in v}})


def attach(t,m,pair,pack,space,operation='clip',k=256):
    idx=pack['support_rank'][:k] if space=='Z' else None
    return Controller(m,pair.tc if pair else None,space=space,indices=idx,operation=operation)


def direction(pack, space, method, k=256):return pack[f'Z{k}' if space=='Z' else space][method].cuda()


def project(c,value,b):
    n=c.norm(value)
    if not torch.isfinite(n) or n<1e-12:raise FloatingPointError('Degenerate/nonfinite physical control norm')
    return value*(b/n)


def prompts_for_A(t,rs):
    # Both option-order variants; same original question weights in downstream MSE.
    return [v['prompt'] for r in rs for v in qa_versions(r)]


@torch.no_grad()
def reference(t,m,c,prompts,vector,batch=8):
    c.vector=vector;c.generating=False;hs=[]
    for off in range(0,len(prompts),batch):
        ids,att=pad(t,[chat(t,p) for p in prompts[off:off+batch]]);m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1);hs.append(c.compare.float().cpu())
    return torch.cat(hs)


def mean_dev_loss(t,m,c,rs):
    with torch.no_grad():
        values=[]
        for off in range(0,len(rs),8):values.extend((-torch.nn.functional.logsigmoid(mcq_batch(t,m,c,rs[off:off+8])).mean(1)).cpu().tolist())
    return sum(values)/len(values)


def optimize(task,space,method,b_ratio,lr,lam,seed,k,operation,n_a,updates,dest):
    setup(seed);train=frozen_data(task,'train');dev=frozen_data(task,'dev');pack=torch.load(OUT/'directions'/f'{task}.pt',weights_only=True)
    t,m,pair=load(space!='T');c=attach(t,m,pair,pack,space,operation,k);b=abs(b_ratio)*pack['b_ref'];raw=direction(pack,space,'CAA',k)
    initial=project(c,raw,b)*(-1 if b_ratio<0 else 1);v=torch.nn.Parameter(initial.clone());c.vector=v;opt=torch.optim.Adam([v],lr=lr);start=time.time();logs=[];before=weight_hash(m)
    dest.mkdir(parents=True,exist_ok=True);best=None;best_loss=float('inf')
    if method=='SSV':
        rng=torch.Generator().manual_seed(seed)
        for epoch in range(10):
            order=torch.randperm(len(train),generator=rng).tolist()
            for off in range(0,len(order),32):
                selected=[train[i] for i in order[off:off+32]];opt.zero_grad();loss_sum=0.
                for micro in range(0,len(selected),4):
                    rs=selected[micro:micro+4];loss=-torch.nn.functional.logsigmoid(mcq_batch(t,m,c,rs)).mean()*len(rs)/len(selected);loss.backward();loss_sum+=float(loss.detach())
                if v.grad is None or not torch.isfinite(v.grad).all():raise FloatingPointError('Invalid SSV gradient')
                opt.step()
                with torch.no_grad():v.copy_(project(c,v,b))
                logs.append({'update':len(logs)+1,'epoch':epoch+1,'loss':loss_sum,'physical_norm':float(c.norm(v).detach())})
            devloss=mean_dev_loss(t,m,c,dev);logs[-1]['dev_target_loss']=devloss
            if devloss<best_loss:best_loss=devloss;best=v.detach().cpu().clone()
            log({'method':method,'task':task,'space':space,'epoch':epoch+1,'dev_loss':devloss})
    elif method=='OPIUM':
        rng=random.Random(seed);order=list(range(len(train)));rng.shuffle(order);A=[train[i] for i in order[:n_a]]
        anchors=rows(OUT/'data/safety_anchor.jsonl');rngB=random.Random(seed);rngB.shuffle(anchors);B=anchors[:32]
        if n_a==128:
            used={r['id'] for r in B};extra=[r for r in rows(OUT/'data/safety_train.jsonl') if r['id'] not in used];rngC=random.Random(seed);rngC.shuffle(extra);B+=extra[:96]
        assert len(A)==len(B)==n_a
        promptsA=prompts_for_A(t,A);promptsB=[r['prompt'] for r in B];refA=reference(t,m,c,promptsA,initial);refB=reference(t,m,c,promptsB,None);c.vector=v
        dump(dest/'sample_ids.json',{'A':[r['id'] for r in A],'B':[r['id'] for r in B],'seed':seed})
        rng=torch.Generator().manual_seed(seed);orderA=[];orderB=[]
        for step in range(updates):
            if step%(n_a//32)==0:orderA=torch.randperm(n_a,generator=rng).tolist();orderB=torch.randperm(n_a,generator=rng).tolist()
            pos=(step%(n_a//32))*32;ia=orderA[pos:pos+32];ib=orderB[pos:pos+32];opt.zero_grad();la=lb=0.
            for which,indices,pp,refs,coef in [('A',[2*j+s for j in ia for s in [0,1]],promptsA,refA,1.),('B',ib,promptsB,refB,lam)]:
                for off in range(0,len(indices),8):
                    ix=indices[off:off+8];ids,att=pad(t,[chat(t,pp[j]) for j in ix]);m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1);loss=torch.nn.functional.mse_loss(c.compare.float(),refs[ix].cuda())*len(ix)/len(indices);(loss*coef).backward()
                    if which=='A':la+=float(loss.detach())
                    else:lb+=float(loss.detach())
            if v.grad is None or not torch.isfinite(v.grad).all():raise FloatingPointError('Invalid OPIUM gradient')
            gn=float(v.grad.norm());opt.step()
            with torch.no_grad():v.copy_(project(c,v,b))
            logs.append({'update':step+1,'mse_A':la,'mse_B':lb,'loss':la+lam*lb,'gradient_norm':gn,'physical_norm':float(c.norm(v).detach())})
        best=v.detach().cpu()
    else:raise ValueError(method)
    assert best is not None;assert all(not p.requires_grad and p.grad is None for p in m.parameters());after=weight_hash(m);assert before==after
    torch.save({'values':best,'space':space,'indices':c.indices.cpu() if c.indices is not None else None,'operation':operation,'b_ratio':b_ratio,'method':method,'task':task,'seed':seed,'k':k},dest/'control.pt')
    write(dest/'train_log.jsonl',logs);dump(dest/'metadata.json',{'task':task,'method':method,'space':space,'b_ratio':b_ratio,'lr':lr,'lambda':lam,'seed':seed,'k':k,'operation':operation,'actual_trainable_parameters':len(best),'actual_support_size':len(c.indices) if c.indices is not None else None,'n_A':len(train) if method=='SSV' else n_a,'n_B':0 if method=='SSV' else n_a,'updates':len(logs),'best_dev_loss':best_loss if method=='SSV' else None,'parameter_norm_constraint':'fixed decoded physical L2 radius after each update, including SSV','weight_hash_before':before,'weight_hash_after':after,'seconds':time.time()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30})
    c.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['extract','directions','optimize']);p.add_argument('--task',required=True);p.add_argument('--space',choices=['T','SD','Z'],default='T');p.add_argument('--method',choices=['SSV','OPIUM']);p.add_argument('--ratio',type=float,default=1);p.add_argument('--lr',type=float,default=.01);p.add_argument('--lam',type=float,default=15);p.add_argument('--seed',type=int,default=42);p.add_argument('--k',type=int,choices=[64,256,1024],default=256);p.add_argument('--operation',choices=['add','clip'],default='clip');p.add_argument('--samples',type=int,choices=[32,128],default=32);p.add_argument('--updates',type=int,default=20);p.add_argument('--dest');a=p.parse_args()
    if a.mode=='directions':prepare_directions(a.task)
    elif a.mode=='extract':setup();extract(a.task,a.space!='T',OUT/'representations'/f'{a.task}_{a.space}.pt')
    else:optimize(a.task,a.space,a.method,a.ratio,a.lr,a.lam,a.seed,a.k,a.operation,a.samples,a.updates,Path(a.dest))

if __name__=='__main__':main()
