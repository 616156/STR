"""Qwen3 inference-only temporary reuse; same GEMMs and BF16 multiply result."""
import torch,json,hashlib
from pathlib import Path
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP
from transformers.activations import SiLUActivation
ORIGINAL=Qwen3MLP.forward

def compact_forward(self,x):
 assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled() and not x.requires_grad
 assert not torch.is_autocast_enabled(x.device.type) and not torch.compiler.is_compiling()
 assert isinstance(self.act_fn,(torch.nn.SiLU,SiLUActivation)) and not getattr(self.act_fn,'inplace',False)
 assert not self._forward_hooks and not self._forward_pre_hooks
 assert not any(p.requires_grad for p in self.parameters())
 gate=self.act_fn(self.gate_proj(x));up=self.up_proj(x)
 assert gate.dtype==up.dtype==x.dtype==torch.bfloat16 and gate.shape==up.shape and gate.stride()==up.stride()
 assert gate.untyped_storage().data_ptr()!=x.untyped_storage().data_ptr() and gate.untyped_storage().data_ptr()!=up.untyped_storage().data_ptr()
 gate.mul_(up);del up
 return self.down_proj(gate)

def install():
 Qwen3MLP.forward=compact_forward
 print('JUDGE_COMPACT_MLP '+json.dumps(dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),operation='reuse fresh SiLU gate buffer for same-shape BF16 product; unchanged GEMMs; inference/eager only')),flush=True)
