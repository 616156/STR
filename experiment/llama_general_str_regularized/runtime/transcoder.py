"""Pinned public single-layer TC. Differentiable; no error addback."""
import ast,contextlib,json
import torch
from safetensors.torch import load_file
from spec import ROOT,SPEC,TC_PATH,language
class Transcoder(torch.nn.Module):
 def __init__(self,candidate=1):
  super().__init__();self.path=TC_PATH.parent;w=load_file(str(TC_PATH));self.native_dtype=next(iter(w.values())).dtype
  if SPEC['family']=='llama':
   w={'w_enc':w['W_enc'].T.contiguous(),'w_dec':w['W_dec'],'b_enc':w['b_enc'],'b_dec':w['b_dec']};w['threshold']=torch.zeros(w['b_enc'].shape) # audit/check compatibility buffer only; never used by TopK forward
  for k,v in w.items():self.register_buffer(k,v.float().cuda())
  self.stats={};self.last_z=None;self.capture=False
 def encode(self,x):
  if SPEC['family']=='llama':
   pre=torch.nn.functional.linear(x.to(self.native_dtype),self.w_enc.T.to(self.native_dtype),self.b_enc.to(self.native_dtype));ix=pre.topk(128,dim=-1).indices;gate=torch.zeros_like(pre).scatter_(-1,ix,1);return pre*gate
  pre=x.float()@self.w_enc+self.b_enc;return torch.where(pre>self.threshold,torch.relu(pre),0.)
 def decode(self,z):
  if SPEC['family']=='llama':return z.to(self.native_dtype)@self.w_dec.to(self.native_dtype)+self.b_dec.to(self.native_dtype)
  return z@self.w_dec+self.b_dec
 def raw(self,x):return self.decode(self.encode(x))
 def forward(self,x):return self.raw(x).to(x.dtype)
 def official_reference(self):
  if SPEC['family']=='llama':
   source=json.loads((ROOT/'experiment/plans/v16_8_model_sources_20260924.json').read_text())['crv_activation_code']['content'];ns={};exec(source,ns);w=load_file(str(TC_PATH),device='cuda');top=ns['TopK'](128)
   return lambda x:top(torch.nn.functional.linear(x.to(w['W_enc'].dtype),w['W_enc'],w['b_enc']))@w['W_dec']+w['b_dec']
  source=(ROOT/'experiment/cache/v163/official_tutorial.py').read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='JumpReLUSAE');ns={'torch':torch,'nn':torch.nn};exec(compile(ast.Module(body=[node],type_ignores=[]),'official','exec'),ns);ref=ns['JumpReLUSAE'](self.w_enc.shape[0],self.w_enc.shape[1],False).cuda();ref.load_state_dict(load_file(str(TC_PATH)),strict=True);ref.requires_grad_(False);return ref
class Pair:
 def __init__(self,m,candidate=1):
  self.model=m;self.layer=language(m).layers[SPEC['layer']];self.original_mlp=self.layer.mlp;self.original_norm=getattr(self.layer,'post_feedforward_layernorm',None);self.tc=Transcoder();self.identity=torch.nn.Identity()
 @contextlib.contextmanager
 def use(self,student):
  prev=self.layer.mlp;norm=getattr(self.layer,'post_feedforward_layernorm',None);self.layer.mlp=self.tc if student else self.original_mlp
  if SPEC['family']=='gemma':self.layer.post_feedforward_layernorm=self.identity if student else self.original_norm
  try:yield
  finally:
   self.layer.mlp=prev
   if SPEC['family']=='gemma':self.layer.post_feedforward_layernorm=norm
 def install_independent(self):
  self.layer.mlp=self.tc
  if SPEC['family']=='gemma':self.layer.post_feedforward_layernorm=self.identity
  self.original_mlp=None;self.original_norm=None
