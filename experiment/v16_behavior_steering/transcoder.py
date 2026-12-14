"""Public Gemma Scope 2 parameters in original coordinates; no renormalization."""
import ast
from safetensors.torch import load_file
from common import *
import torch,contextlib
CACHE=ROOT/"experiment/cache/v163"
TC_NAMES=["layer_17_width_16k_l0_big","layer_17_width_65k_l0_big","layer_17_width_65k_l0_big_affine"]
def block(m):return m.model.language_model.layers[17]
class Transcoder(torch.nn.Module):
 def __init__(self,candidate):
  super().__init__();self.path=CACHE/TC_NAMES[candidate];self.config=read(self.path/'config.json');weights=load_file(str(self.path/'params.safetensors'))
  assert self.config['hf_hook_point_in']=='model.layers.17.pre_feedforward_layernorm.output'
  assert self.config['hf_hook_point_out']=='model.layers.17.post_feedforward_layernorm.output'
  for k,v in weights.items():self.register_buffer(k,v.float().cuda())
  self.stats={};self.last_z=None;self.capture=False
 def encode(self,x):
  pre=x.float()@self.w_enc+self.b_enc;return torch.where(pre>self.threshold,torch.relu(pre),0.)
 def raw(self,x):
  z=self.encode(x);sparse=z@self.w_dec+self.b_dec;skip=x.float()@self.affine_skip_connection if hasattr(self,'affine_skip_connection') else torch.zeros_like(sparse)
  if self.capture:
   self.last_z=z;self.stats={'l0':float((z!=0).sum(-1).float().mean()),'output_norm':float((sparse+skip).norm(dim=-1).mean()),'sparse_norm':float(sparse.norm(dim=-1).mean()),'affine_norm':float(skip.norm(dim=-1).mean())}
  return sparse+skip
 def forward(self,x):return self.raw(x).to(x.dtype)
 def official_reference(self):
  text=(CACHE/'official_tutorial.py').read_text();tree=ast.parse(text);node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='JumpReLUSAE');namespace={'torch':torch,'nn':torch.nn};exec(compile(ast.Module(body=[node],type_ignores=[]),'official_gemma_scope_2_tutorial','exec'),namespace)
  ref=namespace['JumpReLUSAE'](self.w_enc.shape[0],self.w_enc.shape[1],self.config['affine_connection']).cuda();ref.load_state_dict(load_file(str(self.path/'params.safetensors')),strict=True);ref.requires_grad_(False);return ref
class Pair:
 def __init__(self,m,candidate):
  self.model=m;self.layer=block(m);self.original_mlp=self.layer.mlp;self.original_norm=self.layer.post_feedforward_layernorm;self.tc=Transcoder(candidate);self.identity=torch.nn.Identity()
 @contextlib.contextmanager
 def use(self,student):
  prev=(self.layer.mlp,self.layer.post_feedforward_layernorm)
  if student:self.layer.mlp=self.tc;self.layer.post_feedforward_layernorm=self.identity
  else:self.layer.mlp=self.original_mlp;self.layer.post_feedforward_layernorm=self.original_norm
  try:yield
  finally:self.layer.mlp,self.layer.post_feedforward_layernorm=prev
 def install_independent(self):
  self.layer.mlp=self.tc;self.layer.post_feedforward_layernorm=self.identity;self.original_mlp=None;self.original_norm=None
