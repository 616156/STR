"""Bounded one-candidate measurement after data gate fails; not stage A ranking."""
import os,argparse,time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from .v12_common import *
from .v12_sae import SAE
from .v8_model import V8Runner

def run(layer):
    c=cfg();c['model']['layer']=layer;r=V8Runner(c,32,8);sel=read(out()/f'candidates/layer{layer}/selection.json');sae=SAE(out()/f'sae/layer{layer}/selected.npz',r.device);j=sel['stat8'][0];init=out()/('precheck/dense_tiny/initial.pt' if layer==12 else f'precheck/dense_layer{layer}/initial.pt');r.beta=float(torch.load(init,weights_only=True)['beta']);dest=out()/f'effect_pilot/layer{layer}';dest.mkdir(parents=True,exist_ok=True);rr=data('tiny32');beg=time.time()
    for sign in [-1,1]:
        with torch.no_grad():r.d.copy_(sign*sae.W_dec[j]/sae.W_dec[j].norm())
        label='minus' if sign==-1 else 'plus';pp=r.generate(rr,dest/f'{label}_generations.jsonl',1.,1);write_rows(dest/f'{label}_judge_input.jsonl',[dict(x,prompt=byid(rr)[x['sample_id']]['prompt']) for x in pp])
    dump(dest/'complete.json',dict(status='ENGINEERING_MEASUREMENT_ONLY',layer=layer,feature=j,beta=r.beta,signs=[-1,1],alpha=1,n=64,seconds=time.time()-beg,selection='top output-statistical candidate only, frozen before its effects',not_causal_ranking=True,no_dev_test=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layer',type=int,required=True);run(p.parse_args().layer)
