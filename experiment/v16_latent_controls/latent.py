"""Genuine post-JumpReLU / pre-decoder feature editing. Never uses a residual hook."""
from env import *
from common import *
class LatentControl:
 def __init__(self,tc):
  self.tc=tc;self.base_encode=tc.encode;self.indices=None;self.vector=None;self.alpha=0.;self.mode='clip';self.starts=None;self.capture=False;self.before=None;self.after=None;self.audit_enabled=False;self.stats=None
  tc.encode=self.encode
 def configure(self,indices,vector,mode='clip',alpha=1.):
  self.indices=indices.to(device='cuda',dtype=torch.long);self.vector=vector;self.mode=mode;self.alpha=alpha
 def reset_audit(self):self.stats=torch.zeros(10,device='cuda',dtype=torch.float64)
 def encode(self,x):
  z=self.base_encode(x)
  if self.capture:self.before=z
  if self.vector is None or self.alpha==0:
   if self.capture:self.after=z
   return z
  old=z.index_select(-1,self.indices);delta=self.alpha*self.vector
  positions=torch.arange(z.shape[1],device=z.device)[None,:];starts=torch.full((z.shape[0],1),z.shape[1]-1,device=z.device) if self.starts is None else self.starts[:,None];mask=positions>=starts
  edited=old+delta
  if self.mode=='clip':edited=edited.clamp_min(0)
  else:assert self.mode=='add'
  new=torch.where(mask[...,None],edited,old)
  # The decoder in Transcoder.raw receives THIS modified latent tensor.
  result=z.index_copy(-1,self.indices,new)
  if self.capture:self.after=result
  if self.audit_enabled:
   with torch.no_grad():
    a=old[mask];b=new[mask];d=b-a;dn=(d@self.tc.w_dec.index_select(0,self.indices)).norm(dim=-1);threshold=self.tc.threshold.index_select(0,self.indices)
    values=torch.stack([torch.ones_like(dn).sum(),(d!=0).sum().float(),(b<0).sum().float(),(a>0).sum().float(),(b>0).sum().float(),((b>0)&(b<=threshold)).sum().float(),dn.sum(),dn.max(),d.norm(dim=-1).sum(),((a==0)&(b>0)).sum().float()]).double()
    self.stats[:7]+=values[:7];self.stats[7]=torch.maximum(self.stats[7],values[7]);self.stats[8:]+=values[8:]
  return result
 def audit(self):
  v=self.stats.cpu().tolist();n=v[0]
  return {'controlled_positions':int(n),'mean_changed_features':v[1]/max(n,1),'mean_negative_selected_features':v[2]/max(n,1),'mean_selected_L0_before':v[3]/max(n,1),'mean_selected_L0_after':v[4]/max(n,1),'mean_positive_below_original_threshold':v[5]/max(n,1),'mean_actual_decoded_delta_norm':v[6]/max(n,1),'max_actual_decoded_delta_norm':v[7],'mean_actual_latent_delta_norm':v[8]/max(n,1),'mean_newly_activated_selected_features':v[9]/max(n,1),'scope':'all newly generated prefill-last and decode positions in this process dataset; reused fast prefixes have separate audit','k':len(self.indices)}
 def close(self):self.tc.encode=self.base_encode;self.before=None;self.after=None

def scaled_vector(tc,pack,method):
 idx=pack[method]['indices'].cuda();v=pack[method]['values'].float().cuda();norm=(v@tc.w_dec.index_select(0,idx)).norm();assert norm>0
 return idx,v*(pack['r_T']/norm)

def weight_hash(model):
 h=hashlib.sha256()
 for name,p in list(model.named_parameters())+list(model.named_buffers()):h.update(name.encode());h.update(p.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
 return h.hexdigest()
