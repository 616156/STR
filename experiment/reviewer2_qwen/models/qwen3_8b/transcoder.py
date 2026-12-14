"""Native Qwen PLT: FP32 optimization masters, published BF16 arithmetic.
Published keys determine ReLU versus JumpReLU. No TopK, error addback, skip,
input scaling, or extra normalization. Shared semantics for Qwen8B/14B.
"""
import ast,contextlib
from pathlib import Path
from typing import Literal
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from spec import SPEC,TC_PATH,SOURCE_DIR,language

class Transcoder(torch.nn.Module):
 def __init__(self,candidate=1):
  super().__init__();self.path=TC_PATH.parent;weights=load_file(str(TC_PATH))
  required={'W_enc','W_dec','b_enc','b_dec'}
  assert required<=set(weights) and set(weights)<=required|{'activation_function.threshold'},'Unexpected TC tensor/skip keys'
  self.native_dtype=weights['W_enc'].dtype
  assert self.native_dtype==torch.bfloat16 and all(v.dtype==self.native_dtype for v in weights.values())
  assert weights['W_enc'].shape==weights['W_dec'].shape==(weights['b_enc'].numel(),weights['b_dec'].numel())
  self.activation_kind='jumprelu' if 'activation_function.threshold' in weights else 'relu'
  assert SPEC.get('activation',self.activation_kind)==self.activation_kind
  converted={'w_enc':weights['W_enc'].T.contiguous(),'w_dec':weights['W_dec'],'b_enc':weights['b_enc'],'b_dec':weights['b_dec']}
  # Audit-compatible zero threshold for ReLU; encode does not use it as a gate.
  converted['threshold']=weights.get('activation_function.threshold',torch.zeros_like(weights['b_enc']))
  for name,value in converted.items():self.register_buffer(name,value.float().cuda())
  self.stats={};self.last_z=None;self.capture=False
 def encode(self,x):
  pre=F.linear(x.to(self.native_dtype),self.w_enc.T.to(self.native_dtype),self.b_enc.to(self.native_dtype))
  if self.activation_kind=='jumprelu':return pre*(pre>self.threshold.to(self.native_dtype))
  return F.relu(pre)
 def decode(self,z):return z.to(self.native_dtype)@self.w_dec.to(self.native_dtype)+self.b_dec.to(self.native_dtype)
 def raw(self,x):return self.decode(self.encode(x))
 def forward(self,x):return self.raw(x).to(x.dtype)
 def official_reference(self):
  """Use exact pinned upstream class/loader AST bodies, explicit BF16."""
  ns={'torch':torch,'nn':nn,'F':F,'np':np,'safe_open':safe_open,'Path':Path,'Literal':Literal,'get_default_device':lambda:torch.device('cuda')}
  act=SOURCE_DIR/'activation_functions.py';exec(compile(act.read_text(),str(act),'exec'),ns)
  source=SOURCE_DIR/'single_layer_transcoder.py';tree=ast.parse(source.read_text())
  selected=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('SingleLayerTranscoder','load_transcoder')]
  assert len(selected)==2
  exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),ns)
  ref=ns['load_transcoder'](str(TC_PATH),SPEC['layer'],device=torch.device('cuda'),dtype=self.native_dtype,lazy_encoder=False,lazy_decoder=False)
  ref.requires_grad_(False);assert ref.W_skip is None
  return ref
class Pair:
 def __init__(self,m,candidate=1):
  self.model=m;self.layer=language(m).layers[SPEC['layer']];self.original_mlp=self.layer.mlp;self.original_norm=None;self.tc=Transcoder(candidate)
 @contextlib.contextmanager
 def use(self,student):
  previous=self.layer.mlp;self.layer.mlp=self.tc if student else self.original_mlp
  try:yield
  finally:self.layer.mlp=previous
 def install_independent(self):self.layer.mlp=self.tc;self.original_mlp=None;self.original_norm=None
