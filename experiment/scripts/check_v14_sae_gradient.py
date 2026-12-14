import sys,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment.src.v14_common import *
from experiment.src.v14_model import Runner
from experiment.src.v14_train import sae_select
r=Runner('Llama-3.2-3B-Instruct');z=torch.load(modeldir(r.name)/'features.pt',weights_only=True);ids,coeff,mp,mn,sel=sae_select(r,z,12);w=torch.nn.Parameter(coeff);s={'method':'SAE-SSV','layer':12,'alpha':1.,'ids':ids,'coeff':w}
loss=r.loss(data('train')[:1],s);loss.backward();g=w.grad.detach();n=float(g.norm());assert n>1e-9 and torch.isfinite(g).all();v=g/g.norm();vals={}
with torch.no_grad():
 for eps in [-.2,0,.2]:s['coeff']=coeff+eps*v;vals[str(eps)]=float(r.loss(data('train')[:1],s))
out={'ce':float(loss.detach()),'ce_gradient_norm':n,'ce_direction_sweep':vals,'finite_difference':(vals['0.2']-vals['-0.2'])/.4,'latent_dimensions':len(ids),'bottom_model_frozen':all(not p.requires_grad and p.grad is None for p in r.model.parameters()),'sae_frozen':all(not p.requires_grad for p in r.sae(12).buffers())};dump(OUT/'audit/sae_gradient_precheck.json',out);print(out)
