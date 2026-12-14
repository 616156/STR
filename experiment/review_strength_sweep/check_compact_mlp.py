"""Independent full-shape bitwise test using real first-layer weights."""
from prepare import *
import torch,time,gc
from transformers import AutoConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP
from safetensors import safe_open
from judge_compact_mlp import compact_forward,ORIGINAL
path=Path('/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218');config=AutoConfig.from_pretrained(path,local_files_only=True);index=read(path/'model.safetensors.index.json')['weight_map'];mod=Qwen3MLP(config).to(dtype=torch.bfloat16,device='cuda').eval();mod.requires_grad_(False)
for name in ['gate_proj','up_proj','down_proj']:
 key='model.layers.0.mlp.'+name+'.weight'
 with safe_open(path/index[key],framework='pt',device='cpu') as f:getattr(mod,name).weight.data.copy_(f.get_tensor(key).to('cuda'))
torch.manual_seed(42);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high');results=[]
with torch.inference_mode():
 for n in [1,256,13767]:
  gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();x=torch.randn((64,n,config.hidden_size),dtype=torch.bfloat16,device='cuda')
  gate=mod.act_fn(mod.gate_proj(x));up=mod.up_proj(x);expected=gate*up;gate.mul_(up);product_equal=torch.equal(expected.view(torch.int16),gate.view(torch.int16));assert product_equal
  del gate,up,expected;gc.collect();torch.cuda.empty_cache();t=time.time();before=ORIGINAL(mod,x);after=compact_forward(mod,x);out_equal=torch.equal(before.view(torch.int16),after.view(torch.int16));assert out_equal and torch.isfinite(after).all()
  r=dict(shape=list(x.shape),product_bitwise_equal=product_equal,MLP_output_bitwise_equal=out_equal,peak_allocated=torch.cuda.max_memory_allocated(),seconds=time.time()-t);results.append(r);print('MLP_CHECK_PASS',r,flush=True);del x,before,after
E=BASE/'recovery/judge_oom_20261109';dump(E/'compact_mlp_bitwise_check.json',dict(passed=True,checks=results,weights='Qwen3 first MLP layer exact checkpoint weights',implementation_sha256=sha(CODE/'judge_compact_mlp.py'),checker_sha256=sha(CODE/'check_compact_mlp.py'),no_autocast=True,eager_inference_only=True))
