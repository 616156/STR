import sys,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment.src.v14_common import *
from experiment.src.v14_model import Runner
r=Runner('Llama-3.2-3B-Instruct');l=12;w=torch.nn.Parameter(torch.zeros(r.model.config.hidden_size,device='cuda'));spec={'method':'SSV','layer':l,'alpha':1.,'direction':w};sample=data('train')[:1]
loss=r.loss(sample,spec);loss.backward();grad=w.grad.detach();norm=float(grad.norm());assert norm>1e-8 and torch.isfinite(grad).all();v=grad/grad.norm();vals={}
with torch.no_grad():
 for scale in [-.2,0,.2]:
  spec['direction']=v*scale;vals[str(scale)]=float(r.loss(sample,spec))
assert all(p.grad is None and not p.requires_grad for p in r.model.parameters())
dump(OUT/'audit/gradient_precheck.json',{'loss':float(loss.detach()),'gradient_norm':norm,'gradient_direction_sweep':vals,'finite_difference_derivative':(vals['0.2']-vals['-0.2'])/.4,'autograd_directional_derivative':norm,'lm_frozen':True,'note':'BF16 finite-difference is an approximate diagnostic, not bitwise gradient proof'})
print(read(OUT/'audit/gradient_precheck.json'))
