"""Bounded post-gate failure diagnosis. No optimization or model selection."""
import os,torch
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch.nn.functional as F
from .v12_common import *
from .v8_model import V8Runner

def run():
    r=V8Runner(cfg(),32,8);p=out()/'precheck/dense_tiny';ini=torch.load(p/'initial.pt',weights_only=True,map_location=r.device);fin=torch.load(p/'direction.pt',weights_only=True,map_location=r.device);r.beta=fin['beta'];rr=data('tiny32');base={x['sample_id']:dict(generated_token_ids=x['baseline_tokens']) for x in rr};result=[]
    for name,d,alpha in [('B0',fin['direction'],0),('initial',ini['v0']/ini['v0'].norm(),1),('final_a05',fin['direction'],.5),('final_a1',fin['direction'],1),('final_a2',fin['direction'],2)]:
        with torch.no_grad():r.d.copy_(d)
        metrics={}
        for g in ['R','K','G','H']:
            sub=[x for x in rr if x['condition']==g];ce=[];early=[];kl=[]
            with torch.no_grad():
                for x in sub:
                    y=r.target(x['reference_answer']);z,_=r.forward_answers([x],[y],alpha);ls=F.cross_entropy(z[0].float(),torch.tensor(y,device=r.device),reduction='none');ce.append(float(ls.mean()));early.append(float(ls[:8].mean()));kl.append(float(r.kl([x],base,alpha).mean()))
            metrics[g]=dict(reference_ce=sum(ce)/len(ce),first8_ce=sum(early)/len(early),baseline_output_kl=sum(kl)/len(kl))
        result.append(dict(state=name,alpha=alpha,groups=metrics))
        if name in ['final_a05','final_a2']:
            pred=r.generate(rr,p/f'{name}_generations.jsonl',alpha,1);write_rows(p/f'{name}_judge_input.jsonl',[dict(x,prompt=byid(rr)[x['sample_id']]['prompt']) for x in pred])
    # Gradients of the actual predeclared objective at the final direction.
    with torch.no_grad():r.d.copy_(fin['direction'])
    grads={}
    for g in ['R','K','G','H']:
        sub=[x for x in rr if x['condition']==g];r.d.grad=None
        for x in sub:
            cw={'R':1,'K':0,'G':.5,'H':.5}[g]
            if cw:(r.ce([x]).mean()*cw/len(sub)).backward()
            if g!='R':(r.kl([x],base).mean()*.5/len(sub)).backward()
        grads[g]=r.d.grad.detach().clone()
    prot=grads['K']+grads['G']+grads['H'];dot=float(torch.nn.functional.cosine_similarity(grads['R'],prot,dim=0));norms={g:float(v.norm()) for g,v in grads.items()}
    dump(p/'objective_diagnostics.json',dict(states=result,gradient_norms=norms,R_vs_protection_gradient_cosine=dot,diagnostic_only=True))
if __name__=='__main__':run()
