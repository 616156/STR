"""V12 engineering throughput pilot; not a trained behavioral comparison."""
import os,time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch,numpy as np
from .v12_common import *
from .v8_model import V8Runner
from .v12_sae import SAE

def throughput():
    r=V8Runner(cfg(),32,8);rr=[dict(x,split='throughput') for x in data('mining') if x['condition']=='candidate'][:8]
    hs=[]
    def capture(m,a,o):hs.append((o[0] if isinstance(o,tuple) else o)[0,-1].detach().float())
    h=r.module.register_forward_hook(capture)
    with torch.no_grad():
        for x in rr:r.model.model(input_ids=torch.tensor([r.encode(x['prompt'])],device=r.device),use_cache=False)
    h.remove();r.beta=float(.1*torch.stack(hs).square().sum(-1).mean().sqrt())
    sae=SAE(out()/'sae/layer12/selected.npz',r.device);torch.manual_seed(1200)
    feats=torch.randperm(16384)[:8].tolist();beg=time.time();generated=[]
    for j in feats:
        with torch.no_grad():r.d.copy_(sae.W_dec[j]/sae.W_dec[j].norm())
        pred=r.generate(rr,out()/f'precheck/throughput/feature{j}.jsonl',1.,1)
        generated += [dict(x,sample_id=f"feature{j}:{x['sample_id']}",original_sample_id=x['sample_id'],feature=j,prompt=byid(rr)[x['sample_id']]['prompt']) for x in pred]
    sec=time.time()-beg;write_rows(out()/'precheck/throughput/judge_input.jsonl',generated)
    dump(out()/'precheck/throughput/generation.json',dict(status='COMPLETE',n=len(generated),seconds=sec,samples_per_second=len(generated)/sec,estimated_16384_generation_gpu_hours=16384*sec/len(generated)/3600,beta=r.beta,beta_scope='8 input-only training candidates; throughput only',feature_ids=feats,max_new_tokens=256,batch=8,not_behavior_evidence=True,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
if __name__=='__main__':throughput()
