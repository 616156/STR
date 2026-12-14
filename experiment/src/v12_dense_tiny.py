"""Bounded 200-update 8R/8K/8G/8H reachability gate."""
import os,math,time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from .v12_common import *
from .v8_model import V8Runner

def run(layer=12):
    dest=out()/('precheck/dense_tiny' if layer==12 else f'precheck/dense_layer{layer}');dest.mkdir(parents=True,exist_ok=True)
    if (dest/'trained.json').exists():return
    c=cfg();c['model']['layer']=layer;r=V8Runner(c,32,8);torch.manual_seed(42);rr=data('tiny32');groups={g:[x for x in rr if x['condition']==g] for g in ['R','K','G','H']};capture=[]
    def hook(m,a,o):capture.append((o[0] if isinstance(o,tuple) else o).detach().float())
    handle=r.module.register_forward_hook(hook);prompt_norms={g:[] for g in groups};diff=[]
    with torch.no_grad():
        for x in rr:
            ids=r.encode(x['prompt']);capture.clear();r.model.model(input_ids=torch.tensor([ids],device=r.device),use_cache=False);prompt_norms[x['condition']].append(float(capture[-1][0,-1].square().sum()))
            if x['condition']=='R':
                means=[]
                for y in [r.target(x['reference_answer']),x['baseline_tokens']]:
                    capture.clear();r.model.model(input_ids=torch.tensor([ids+y[:-1]],device=r.device),use_cache=False);h=capture[-1][0,len(ids)-1:len(ids)-1+min(8,len(y))];means.append(h.mean(0))
                diff.append(means[0]-means[1])
    handle.remove();v0=torch.stack(diff).mean(0);r.beta=.1*math.sqrt(sum(sum(v)/len(v) for v in prompt_norms.values())/4)
    with torch.no_grad():r.d.copy_(v0/v0.norm())
    torch.save(dict(v0=v0.cpu(),beta=r.beta,prompt_norms=prompt_norms),dest/'initial.pt')
    baseline={x['sample_id']:dict(generated_token_ids=x['baseline_tokens']) for x in rr};opt=torch.optim.AdamW([r.d],lr=.001,weight_decay=0);beg=time.time();generator=torch.Generator().manual_seed(42)
    history=[]
    for step in range(1,201):
        lr=.0001+.5*.0009*(1+math.cos(math.pi*(step-1)/199));opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True);terms={}
        for g,n in [('R',4),('K',4),('G',2),('H',2)]:
            inds=torch.randperm(len(groups[g]),generator=generator)[:n].tolist();batch=[groups[g][i] for i in inds]
            for i in range(0,n,2):
                sub=batch[i:i+2];cw={'R':1,'K':0,'G':.5,'H':.5}[g]
                if cw:
                    loss=r.ce(sub).sum()*cw/n;loss.backward();terms[g+'_CE']=terms.get(g+'_CE',0)+float(loss.detach())
                if g!='R':
                    loss=r.kl(sub,baseline).sum()*.5/n;loss.backward();terms[g+'_KL']=terms.get(g+'_KL',0)+float(loss.detach())
        gn=float(torch.nn.utils.clip_grad_norm_([r.d],1));opt.step()
        with torch.no_grad():r.d.div_(r.d.norm())
        assert all(p.grad is None for p in r.model.parameters())
        history.append(dict(step=step,loss=sum(terms.values()),grad_norm=gn,seconds=time.time()-beg,**terms))
        if step%20==0:log(f'Dense tiny {step}/200 loss={sum(terms.values()):.4f}');write_rows(dest/'training.jsonl',history)
    torch.save(dict(direction=r.d.detach().cpu(),beta=r.beta),dest/'direction.pt')
    pred=r.generate(rr,dest/'generations.jsonl',1.,1);joined=[dict(x,prompt=byid(rr)[x['sample_id']]['prompt']) for x in pred];write_rows(dest/'judge_input.jsonl',joined)
    dump(dest/'trained.json',dict(status='COMPLETE',steps=200,seconds=time.time()-beg,beta=r.beta,norm=float(r.d.norm()),seed=42,base_frozen=True,train_hash=sha(out()/'data/tiny32.jsonl'),not_formal_method=True))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--layer',type=int,default=12);run(p.parse_args().layer)
