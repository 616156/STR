"""Additional full-model checks for the request-only additive controller."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from .v13_common import *
from .v13_engineering import setup
from .v13_control import Selector

def main():
 r,sae=setup();info=torch.load(out()/'precheck/initial.pt',weights_only=False,map_location='cpu');r.beta=info['beta'];r.configure(sae,info['feature_ids'],info['coeff']);rr=rows(out()/'data/tiny32.jsonl')
 # Mixed sequence lengths cross the 32-position boundary; padding never receives a delta.
 batch=[rr[0],rr[8]];ys=[r.target(x['reference_answer'])[:n] for x,n in zip(batch,[40,9])]
 with torch.no_grad():_,events=r.forward_answers(batch,ys,1,audit=True)
 mask=next(e['mask'] for e in events if 'mask' in e);counts=[sum(a) for a in mask]
 result=dict(window_counts=counts,window_pass=counts==[32,9],original_model_dtype=str(next(r.model.parameters()).dtype))
 # Full FP32 finite difference on the real downstream model, not a surrogate loss.
 r.model.float();one=[rr[0]];targets=[r.target(rr[0]['reference_answer'])[:12]]
 def loss():
  logits,_=r.forward_answers(one,targets,1)
  return torch.nn.functional.cross_entropy(logits[0].float(),torch.tensor(targets[0],device=r.device))
 v=loss();v.backward();g=r.w.grad.detach().clone();direction=g/g.norm().clamp_min(1e-8);analytic=float(g@direction);initial=r.w.detach().clone();results=[]
 for rel_eps in [1e-2,1e-3]:
  eps=rel_eps*max(float(initial.norm()),1.)
  with torch.no_grad():
   r.w.copy_(initial+eps*direction);plus=float(loss());r.w.copy_(initial-eps*direction);minus=float(loss());r.w.copy_(initial)
  fd=(plus-minus)/(2*eps);results.append(dict(epsilon=eps,analytic=analytic,finite_difference=fd,relative_error=abs(fd-analytic)/max(abs(analytic),1e-8)))
 result['finite_difference']=results;result['gradient_pass']=min(x['relative_error'] for x in results)<.03;result['base_frozen']=all(not p.requires_grad and p.grad is None for p in r.model.parameters());result['status']='PASS' if result['window_pass'] and result['gradient_pass'] and result['base_frozen'] else 'FAIL'
 dump(out()/'precheck/additional_audit.json',result);log(result)
if __name__=='__main__':main()
