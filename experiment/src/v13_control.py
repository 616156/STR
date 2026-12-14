"""V13 additive SAE controllers; request-conditioned masks never see answer tokens."""
import contextlib,hashlib
import torch
from .v8_model import V8Runner
from .v13_common import dump,read,sha

class Selector(torch.nn.Module):
 def __init__(self,nin,k):
  super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(nin,64),torch.nn.GELU(),torch.nn.Linear(64,k))
 def forward(self,s):return self.net(s).sigmoid()

class V13Runner(V8Runner):
 def configure(self,sae,ids,coeff=None,mode='sae',selector=None,stats=None):
  self.sae=sae;self.feature_ids=torch.as_tensor(ids,device=self.device,dtype=torch.long)
  self.decoder=sae.W_dec[self.feature_ids].detach();self.mode=mode;self.selector=selector;self.stats=stats
  self.w=torch.nn.Parameter(torch.as_tensor(coeff if coeff is not None else torch.ones(len(ids)),device=self.device,dtype=torch.float32).clone())
  self.fixed_mask=None;self.mask_audit=[]
 def vector(self):
  v=self.d if self.mode=='dense' else self.w@self.decoder
  return self.beta*v/v.norm().clamp_min(1e-8)
 def state(self,h):
  h=h.float();z=self.sae.encode(h)[:,self.feature_ids]
  if self.stats is not None:z=(z-self.stats['mean'])/self.stats['std'].clamp_min(1e-6)
  return torch.cat([h/h.square().mean(-1,keepdim=True).add(1e-8).sqrt(),z],-1)
 @contextlib.contextmanager
 def intervene(self,multiplier=1.,mask=None,active_state=None,audit=False):
  events=[];calls=0;cached=None
  def hook(module,args,out):
   nonlocal calls,cached
   h=out[0] if isinstance(out,tuple) else out
   if mask is not None:
    effective=mask & (mask.long().cumsum(-1)<=self.window)
    first=mask.long().argmax(-1)
   else:
    effective=torch.zeros(h.shape[:2],dtype=torch.bool,device=h.device)
    if calls<self.window:effective[:,-1 if calls==0 else 0:]=True
    first=torch.full((h.shape[0],),h.shape[1]-1,device=h.device,dtype=torch.long)
    if active_state is not None:effective &= active_state['active'][:,None]
   if multiplier==0:
    if audit:events.append(dict(call=calls,mask=effective.detach().cpu().tolist()))
    calls+=1;return out
   if cached is None:
    if self.mode=='dense':v=self.vector()[None,:].expand(h.shape[0],-1);m=None
    else:
     raw=self.w@self.decoder;coef=self.beta*self.w/raw.norm().clamp_min(1e-8)
     if self.selector is not None:
      # Teacher-forced batches obtain this state at the final prompt position only.
      state=self.state(h[torch.arange(len(h),device=h.device),first].detach())
      m=self.selector(state)
     elif self.fixed_mask is not None:m=self.fixed_mask.to(h.device).expand(h.shape[0],-1)
     else:m=torch.ones((h.shape[0],len(self.w)),device=h.device)
     v=(m*coef)@self.decoder
    v=v*multiplier;norm=v.norm(dim=-1,keepdim=True)
    v=v*torch.where(norm>abs(multiplier)*self.beta,abs(multiplier)*self.beta/norm.clamp_min(1e-8),torch.ones_like(norm))
    cached=v
    if audit:events.append(dict(kind='control',mask_values=None if m is None else m.detach().cpu().tolist(),norm=v.detach().norm(dim=-1).cpu().tolist()))
   if audit:events.append(dict(call=calls,mask=effective.detach().cpu().tolist()))
   calls+=1
   changed=h+effective[:,:,None]*cached[:,None,:].to(h.dtype)
   return (changed,)+out[1:] if isinstance(out,tuple) else changed
  handle=self.module.register_forward_hook(hook)
  try:yield events
  finally:handle.remove()
 def generate(self,data,path,multiplier=None,progress=4):
  from pathlib import Path
  p=Path(path);meta={'mode':self.mode,'features':self.feature_ids.detach().cpu().tolist(),'w':self.w.detach().cpu().tolist(),'fixed_mask':None if self.fixed_mask is None else self.fixed_mask.detach().cpu().tolist(),'code':sha(__file__)}
  if self.selector is not None:
   hh=hashlib.sha256()
   for v in self.selector.state_dict().values():hh.update(v.detach().float().cpu().numpy().tobytes())
   meta['selector_sha']=hh.hexdigest()
  mp=p.with_suffix('.control.json')
  if mp.exists():assert read(mp)==meta
  else:dump(mp,meta)
  return super().generate(data,path,multiplier,progress)
