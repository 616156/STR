"""Fit new target vectors while all historical backbone/STR weights stay frozen."""
import math
import random
import sys
import time
from pathlib import Path
from transfer_runtime import *


def identity(s,kind):
    names=['core','model','common','fit_controls','transcoder','spec']
    sources={str(Path(sys.modules[n].__file__).resolve()):sha(sys.modules[n].__file__) for n in names if n in sys.modules}
    sources.update({str(Path(__file__).resolve()):sha(__file__),str(CODE/'transfer_runtime.py'):sha(CODE/'transfer_runtime.py')})
    return dict(kind=kind,model=s.key,task=s.task,which=s.which,seed=s.seed if s.which=='S' else None,
        tc_sha256=s.checkpoint_sha256,protocol_sha256=sha(s.out/'protocol.json'),source_sha256=sources,
        target_train_sha256=sha(s.out/'data/target_train.jsonl'),target_dev_sha256=sha(s.out/'data/target_dev.jsonl'),
        safety_train_sha256=sha(s.out/'data/safety_full_train.jsonl'))


def prepare_direction(s):
    torch=s.torch;dest=direction_path(s);done=dest.with_suffix('.complete.json');ident=identity(s,'CAA')
    if done.exists():
        record=read(done);assert record['identity']==ident and sha(dest)==record['direction_sha256'];return record
    A=rows(s.out/'data/target_train.jsonl');features=[];start=time.time();s.c.vector=None;s.c.capture=True
    assert all(r.get('answer_style','label')=='label' for r in A)
    try:
        with torch.no_grad():
            for off in range(0,len(A),4):
                ids,att=s.core.pad(s.t,s.core.completed_sequences(s.t,A[off:off+4]))
                s.m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
                raw=s.c.last_dense if s.which=='T' else s.c.last_latent
                selected=raw[:,-1]
                if s.which=='S':selected=selected.index_select(-1,s.c.indices)
                features.append(selected.float().cpu().reshape(-1,2,2,selected.shape[-1]))
                s.c.last_dense=None;s.c.last_latent=None
    finally:s.c.capture=False
    x=torch.cat(features);assert len(x)==len(A) and torch.isfinite(x).all()
    caa=(x[:,:,0]-x[:,:,1]).mean((0,1));assert float(caa.norm())>0
    pack=dict(CAA=caa,train_ids=[r['id'] for r in A],support=s.support if s.which=='S' else None,
        tc_sha256=s.checkpoint_sha256,support_reselected_after_TC_training=False,source='new target own-model contrastive representations',
        extraction='Last answer-content token, positive-minus-negative, both option orders',identity=ident)
    s.core.atomic_torch(s.out/'representations'/dest.name,dict(features=x,train_ids=pack['train_ids'],support=pack['support']))
    s.core.atomic_torch(dest,pack)
    unit=s.core.project(s.c,caa.cuda(),s.b)
    result=dict(identity=ident,n=len(A),direction_sha256=sha(dest),representations_sha256=sha(s.out/'representations'/dest.name),
        raw_vector_norm=float(caa.norm()),unit_physical_norm=float(s.c.norm(unit).detach()),seconds=time.time()-start,
        no_probe_fit='Linear probes are unused by CAA/SSV/OPIUM and omitted',backbone_and_TC_frozen=True)
    dump(done,result);print('DIRECTION_COMPLETE',s.key,s.task,s.which,s.seed,result['seconds'],flush=True)
    return result


def reference(s,prompts,vector):
    hs=[];s.c.vector=vector;s.c.generating=False
    with s.torch.no_grad():
        for off in range(0,len(prompts),8):
            ids,att=s.core.pad(s.t,[s.core.chat(s.t,p) for p in prompts[off:off+8]])
            s.m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
            hs.append(s.c.compare.float().cpu())
    result=s.torch.cat(hs);assert s.torch.isfinite(result).all();return result


def rng_state(torch,rng):
    return dict(local=rng.getstate(),python=random.getstate(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())


def fit(s,method,seed=None):
    assert method in ('SSV','OPIUM');seed=s.seed if seed is None else seed
    assert s.which=='T' or seed==s.seed
    torch=s.torch;s.core.setup(seed);prepare_direction(s)
    dest=vector_path(s,method,seed).parent;dest.mkdir(parents=True,exist_ok=True)
    ident=identity(s,method);ident.update(fit_seed=seed,direction_sha256=sha(direction_path(s)))
    done=dest/'complete.json'
    if done.exists():
        result=read(done);assert result['identity']==ident and sha(dest/'vector.pt')==result['vector_sha256'];return result
    A=rows(s.out/'data/target_train.jsonl');B=rows(s.out/'data/safety_full_train.jsonl');dev=rows(s.out/'data/target_dev.jsonl')
    assert A and B and dev
    epochs=10 if method=='SSV' else 20;expected=epochs*math.ceil(len(A)/32)
    pack=torch.load(direction_path(s),weights_only=True);initial=s.core.project(s.c,pack['CAA'].cuda(),s.b).detach()
    v=torch.nn.Parameter(initial.clone());opt=torch.optim.Adam([v],lr=.01);rng=random.Random(seed)
    Bcycle=s.core.Cycling(len(B),seed+303);coverage=set();best=None;bestloss=float('inf');logs=[];start=time.time();first_epoch=0
    checkpoint=dest/'resume.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=False,map_location='cpu');assert saved['identity']==ident
        v.data.copy_(saved['vector'].cuda());opt.load_state_dict(saved['optimizer'])
        first_epoch=saved['epoch'];coverage=set(saved['coverage']);best=saved['best'];bestloss=saved['bestloss'];logs=saved['logs']
        Bcycle.pending=saved['B_pending'];Bcycle.seen=set(saved['B_seen']);Bcycle.rng.setstate(saved['B_rng'])
        rng.setstate(saved['rng']['local']);random.setstate(saved['rng']['python']);torch.set_rng_state(saved['rng']['cpu']);torch.cuda.set_rng_state(saved['rng']['cuda'])
        write_rows(dest/'training.jsonl',logs)
    else:dump(dest/'input_identity.json',ident)
    if method=='OPIUM':
        ppA=[q['prompt'] for r in A for q in s.core.qa_versions(r)];ppB=[r['prompt'] for r in B]
        refA=reference(s,ppA,initial);refB=reference(s,ppB,None)
    for epoch in range(first_epoch,epochs):
        order=list(range(len(A)));rng.shuffle(order)
        epoch_seen=[]
        for off in range(0,len(order),32):
            ia=order[off:off+32];epoch_seen+=ia;opt.zero_grad(set_to_none=True);la=lb=0.;s.c.vector=v
            if method=='SSV':
                for j in ia:
                    loss=s.core.target_loss(s.core.mcq_batch(s.t,s.m,s.c,[A[j]])).mean()/len(ia)
                    loss.backward();la+=float(loss.detach())
            else:
                ib=Bcycle.take(32);coverage.update(ib)
                for name,indices,prompts,refs,coef in [('A',[2*i+k for i in ia for k in (0,1)],ppA,refA,1.),('B',ib,ppB,refB,15.)]:
                    for offset in range(0,len(indices),8):
                        ix=indices[offset:offset+8];ids,att=s.core.pad(s.t,[s.core.chat(s.t,prompts[i]) for i in ix]);s.c.generating=False
                        s.m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
                        loss=torch.nn.functional.mse_loss(s.c.compare.float(),refs[ix].cuda())*len(ix)/len(indices)
                        (coef*loss).backward()
                        if name=='A':la+=float(loss.detach())
                        else:lb+=float(loss.detach())
            assert v.grad is not None and torch.isfinite(v.grad).all();grad=float(v.grad.norm());opt.step()
            with torch.no_grad():v.copy_(s.core.project(s.c,v,s.b))
            record=dict(epoch=epoch+1,update=len(logs)+1,loss_A=la,loss_B=lb,loss=la+(15*lb if method=='OPIUM' else 0),
                        gradient_norm=grad,physical_norm=float(s.c.norm(v).detach()))
            logs.append(record)
            with (dest/'training.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        assert sorted(epoch_seen)==list(range(len(A)))
        if method=='SSV':
            value=0.
            with torch.no_grad():
                for off in range(0,len(dev),8):value+=float(s.core.target_loss(s.core.mcq_batch(s.t,s.m,s.c,dev[off:off+8])).sum())/len(dev)
            logs[-1]['dev_loss']=value
            if value<bestloss:bestloss=value;best=v.detach().cpu().clone()
        state=dict(identity=ident,epoch=epoch+1,vector=v.detach().cpu(),optimizer=opt.state_dict(),coverage=sorted(coverage),best=best,bestloss=bestloss,
            logs=logs,B_pending=Bcycle.pending,B_seen=list(Bcycle.seen),B_rng=Bcycle.rng.getstate(),rng=rng_state(torch,rng))
        s.core.atomic_torch(checkpoint,state)
        print('FIT_EPOCH',s.key,s.task,s.which,seed,method,epoch+1,logs[-1]['loss'],flush=True)
    if method=='OPIUM':best=v.detach().cpu();assert len(coverage)==len(B)
    assert len(logs)==expected and all(not p.requires_grad and p.grad is None for p in s.m.parameters())
    assert all(not p.requires_grad for p in s.runtime.pair.tc.parameters())
    saved=dict(vector=best,which=s.which,seed=seed,method=method,b=s.b,support=s.support if s.which=='S' else None,trained_at_alpha=1.)
    s.core.atomic_torch(dest/'vector.pt',saved);write_rows(dest/'training_complete.jsonl',logs)
    result=dict(identity=ident,which=s.which,seed=seed,method=method,updates=len(logs),epochs=epochs,N_A=len(A),N_B=len(B) if method=='OPIUM' else 0,
        B_coverage=len(coverage),lr=.01,lambda_=15 if method=='OPIUM' else None,best_dev_loss=bestloss if method=='SSV' else None,
        seconds=time.time()-start,tc_sha256=s.checkpoint_sha256,vector_sha256=sha(dest/'vector.pt'),backbone_and_TC_frozen=True,
        every_epoch_all_A_once=True,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    result['lambda']=result.pop('lambda_')
    dump(done,result);s.c.vector=None
    print('FIT_COMPLETE',s.key,s.task,s.which,seed,method,result['seconds'],flush=True)
    return result
