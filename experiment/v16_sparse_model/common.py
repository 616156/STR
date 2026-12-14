"""V16.2: immutable data/config helpers and standalone partial-MLP replacement."""
import contextlib, hashlib, json, os, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('NEUROSEP_V16_RUN',str(ROOT/'experiment/outputs/v16_sparse_model/v16_20260923')))
MODEL=ROOT/'experiment/cache/models/Llama-3.2-3B-Instruct'
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x]
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(y,ensure_ascii=False)+'\n' for y in x))
def append(p,x):
 with Path(p).open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def key(x):return hashlib.sha256(' '.join(x.lower().split()).encode()).hexdigest()
def log(s):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),s,flush=True)
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');torch.save(x,q);q.replace(p)
def setup(seed=42):
 assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(i) for i in range(2,8)]
 torch.set_num_threads(6);torch.manual_seed(seed);random.seed(seed)
 torch.backends.cuda.matmul.allow_tf32=True
 torch.backends.cudnn.allow_tf32=True
 torch.set_float32_matmul_precision('high')
def tokenizer():
 t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);t.pad_token=t.eos_token;t.padding_side='left';return t
def load_model():
 m=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval();m.requires_grad_(False);return m

class Transcoder(torch.nn.Module):
 def __init__(self,d=3072,width=12288,k=128):
  super().__init__();self.k=k;self.d=d;self.width=width
  self.encoder=torch.nn.Linear(d,width)
  self.raw_decoder=torch.nn.Parameter(torch.randn(width,d)*.02)
  self.bias=torch.nn.Parameter(torch.zeros(d))
  self.register_buffer('last_active',torch.zeros(width,dtype=torch.long));self.register_buffer('tokens_seen',torch.zeros((),dtype=torch.long))
  self.register_buffer('support',torch.empty(0,dtype=torch.long));self.control=None;self.alpha=0.
  self.track=False;self.capture=False;self.aux_enabled=False;self.last_aux=None;self.stats={};self.last_input=None;self.last_output=None
 @property
 def decoder(self):return F.normalize(self.raw_decoder,dim=1)
 def forward(self,x):
  dtype=x.dtype
  with torch.autocast('cuda',dtype=torch.bfloat16):
   pre=self.encoder(x);values,ids=F.relu(pre).topk(self.k,dim=-1)
   z=torch.zeros_like(pre).scatter(-1,ids,values)
   dec=self.decoder
   y=z@dec+self.bias
   if self.control is not None and self.alpha!=0:y=y+self.alpha*(self.control@dec[self.support])
   self.last_aux=None
   if self.aux_enabled:
    dead=(self.tokens_seen-self.last_active)>100000
    if dead.any():
     did=dead.nonzero().flatten();vv,ii=pre[...,did].topk(min(32,len(did)),dim=-1)
     # AuxK uses signed preactivations so negative dead units still receive gradients.
     zz=torch.zeros_like(pre).scatter(-1,did[ii],vv)
     self.last_aux=zz@dec
   if self.track:
    with torch.no_grad():
     n=x.numel()//x.shape[-1];self.tokens_seen.add_(n);active=ids[values>0].unique();self.last_active[active]=self.tokens_seen
     self.stats={'l0':float((values>0).float().sum(-1).mean()),'dead_fraction':float(dead.float().mean()) if self.aux_enabled else float(((self.tokens_seen-self.last_active)>100000).float().mean())}
   if self.capture:self.last_input=x;self.last_output=y
  return y.to(dtype)
 def initialize(self,orig,x,y):
  with torch.no_grad():
   # Informed initialization only; full fitting still required.
   w=torch.cat([orig.gate_proj.weight,orig.up_proj.weight],0)[:self.width].float()
   self.encoder.weight.copy_(w);self.encoder.bias.zero_()
   self.raw_decoder.copy_(torch.cat([orig.down_proj.weight.T]*2,0)[:self.width].float())
   self.bias.copy_(y.float().mean(tuple(range(y.ndim-1))))
 def snapshot(self):return {k:v.detach().cpu() for k,v in self.state_dict().items()}

class Replacement:
 def __init__(self,model,layers,k=128,checkpoint=None):
  self.model=model;self.layers=layers;self.original={i:model.model.layers[i].mlp for i in layers}
  self.mods=torch.nn.ModuleDict({str(i):Transcoder(k=k).cuda() for i in layers})
  if checkpoint:
   data=torch.load(checkpoint,map_location='cpu',weights_only=True)
   for i in layers:self.mods[str(i)].load_state_dict(data['modules'][str(i)])
 @contextlib.contextmanager
 def use(self,active=True):
  old={i:self.model.model.layers[i].mlp for i in self.layers}
  for i in self.layers:self.model.model.layers[i].mlp=self.mods[str(i)] if active else self.original[i]
  try:yield
  finally:
   for i in self.layers:self.model.model.layers[i].mlp=old[i]
 def checkpoint(self,p,meta):save(p,{'modules':{k:v.snapshot() for k,v in self.mods.items()},'meta':meta})
 def release_capture(self):
  for x in self.mods.values():x.last_input=None;x.last_output=None;x.last_aux=None

def distribution_metrics(t,s,ids):
 """Full-vocabulary teacher->student KL and next-token NLL; no top-k truncation."""
 tp=t.float().log_softmax(-1);sp=s.float().log_softmax(-1)
 kl=(tp.exp()*(tp-sp)).sum(-1).mean()
 tn=F.cross_entropy(t[:,:-1].float().reshape(-1,t.shape[-1]),ids[:,1:].reshape(-1))
 sn=F.cross_entropy(s[:,:-1].float().reshape(-1,s.shape[-1]),ids[:,1:].reshape(-1))
 return kl,tn,sn
