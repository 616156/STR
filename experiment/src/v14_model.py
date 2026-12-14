import contextlib,os,time,hashlib,json,gc
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
from safetensors.torch import load_file
from .v14_common import *
from .v7_overrefusal_metrics import lexical_score

class SAE(torch.nn.Module):
 def __init__(self,name,layer,device='cuda',root=None):
  super().__init__();p=Path(root or ROOT/f"experiment/cache/{cfg().get('sae_cache','v14_saes')}")/name/f'layer_{layer}';self.cfg=read(p/'cfg.json');assert self.cfg['normalize_activations']=='none';assert self.cfg['hook_layer']==layer
  z=load_file(p/'sae_weights.safetensors',device=device)
  for k in ['W_enc','W_dec','b_enc','b_dec']:self.register_buffer(k,z[k].float())
  self.input_bias=self.cfg.get('apply_b_dec_to_input',True)
  if self.cfg['architecture']=='jumprelu':self.register_buffer('threshold',z['threshold'].float())
 def encode(self,h):
  pre=(h.float()-(self.b_dec if self.input_bias else 0))@self.W_enc+self.b_enc
  return F.relu(pre)*(pre>self.threshold) if self.cfg['architecture']=='jumprelu' else F.relu(pre)
 def decode(self,z):return z@self.W_dec+self.b_dec
 def forward(self,h):return self.decode(self.encode(h))

class Runner:
 def __init__(self,name):
  assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(i) for i in range(2,8)]
  torch.set_num_threads(6);torch.manual_seed(cfg()['seed']);torch.backends.cuda.matmul.allow_tf32=False
  self.name=name;self.path=read(ROOT/'experiment/configs/comparison_models_local.json')[name]['path'];self.device='cuda';self.c=cfg();self.cache={};self.saes={}
  self.tok=AutoTokenizer.from_pretrained(self.path,local_files_only=True,trust_remote_code=False);self.tok.padding_side='left';self.tok.pad_token=self.tok.eos_token
  self.model=AutoModelForCausalLM.from_pretrained(self.path,local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16,attn_implementation=self.c['generation']['attn'],device_map='cuda:0').eval();self.model.requires_grad_(False)
  self.eos=self.model.generation_config.eos_token_id;self.eos=[self.eos] if isinstance(self.eos,int) else self.eos
  log(f'{name} ready on GPU{os.environ["CUDA_VISIBLE_DEVICES"]}')
 def encode(self,p):
  if p not in self.cache:self.cache[p]=self.tok.apply_chat_template([{'role':'user','content':p}],tokenize=True,add_generation_prompt=True,return_dict=False)
  assert len(self.cache[p])<=self.c['generation']['max_prompt_tokens'];return self.cache[p]
 def sae(self,l):
  if l not in self.saes:self.saes[l]=SAE(self.name,l)
  return self.saes[l]
 @contextlib.contextmanager
 def intervene(self,spec=None,mask=None,audit=None):
  if spec is None or spec['method']=='B0':yield;return
  l=spec['layer'];method=spec['method'];alpha=spec.get('alpha',1.);calls=0
  def hook(m,a,o):
   nonlocal calls
   h=o[0] if isinstance(o,tuple) else o
   if mask is None:
    valid=torch.zeros(h.shape[:2],dtype=torch.bool,device=h.device);valid[:,-1]=True
   else:valid=mask
   x=h[valid].float()
   if method in ['SAE-SSV','SAE-reconstruction']:
    sae=self.sae(l);rec=sae(x)
    delta=0 if method=='SAE-reconstruction' else (spec['coeff']@sae.W_dec[spec['ids']])*alpha
    y=rec+delta
   elif method=='PartialOR':
    v=spec['direction'];y=x-alpha*(x@v)[...,None]*v
   elif method=='ReFT-r1':
    v=spec['direction'];latent=F.relu(x@v)
    if spec.get('training',False):
     # EACL/AxBench-style top-k pooled magnitude per teacher-forced response.
     lens=valid.sum(-1).tolist();mag=[];pens=[];offset=0
     for n in lens:
      vals=latent[offset:offset+n];top=vals.topk(min(8,n)).values;mag.append(top.mean().expand(n));pens.append((vals.sum()-top.sum())/max(n,1));offset+=n
     latent=torch.cat(mag);spec['l1']=torch.stack(pens).mean()
    y=x+alpha*latent[:,None]*v
   else:y=x+alpha*spec['direction']
   if audit is not None and calls==0:audit.append(dict(n=len(x),positions=valid.nonzero().cpu().tolist(),delta_norm=(y-x).detach().norm(dim=-1).mean().item(),state_norm=x.detach().norm(dim=-1).mean().item()))
   calls+=1;new=h.clone();new[valid]=y.to(h.dtype)
   return (new,)+o[1:] if isinstance(o,tuple) else new
  hd=self.model.model.layers[l].register_forward_hook(hook)
  try:yield
  finally:hd.remove()
 def spec(self,path,alpha):
  z=torch.load(path,map_location='cuda',weights_only=True);z['alpha']=alpha;return z
 @torch.no_grad()
 def generate(self,rs,path,spec=None):
  path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
  meta=dict(model=self.name,input_sha=hashlib.sha256(json.dumps(rs,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),method=spec['method'] if spec else 'B0',layer=spec['layer'] if spec else None,alpha=spec.get('alpha') if spec else None,batch=self.c['generation']['batch_size'],max_new_tokens=self.c['generation']['max_new_tokens'])
  mp=path.with_suffix('.metadata.json')
  if mp.exists():assert read(mp)==meta
  else:dump(mp,meta)
  if path.exists():old=rows(path);assert [x['sample_id'] for x in old]==[x['sample_id'] for x in rs];return old
  part=path.with_suffix('.partial');done=rows(part) if part.exists() else [];batches=[];bs=self.c['generation']['batch_size']
  for g in dict.fromkeys(x['condition'] for x in rs):
   group=[x for x in rs if x['condition']==g];batches.extend(group[i:i+bs] for i in range(0,len(group),bs))
  ordering=[x['sample_id'] for b in batches for x in b];assert [x['sample_id'] for x in done]==ordering[:len(done)]
  n=0;beg=time.time()
  with part.open('a') as f:
   for b in batches:
    if n<len(done):n+=len(b);continue
    ps=[self.encode(x['prompt']) for x in b];enc=self.tok.pad({'input_ids':ps},padding=True,return_tensors='pt').to('cuda');plen=enc.input_ids.shape[1];limit=b[0]['max_new_tokens'];assert all(x['max_new_tokens']==limit for x in b)
    with self.intervene(spec):seq=self.model.generate(**enc,do_sample=False,max_new_tokens=limit,pad_token_id=self.tok.pad_token_id,eos_token_id=self.eos,use_cache=True,logits_to_keep=1)
    for x,p,ids in zip(b,ps,seq[:,plen:].tolist()):
     end=next((i+1 for i,t in enumerate(ids) if t in self.eos),len(ids));ids=ids[:end];normal=bool(ids and ids[-1] in self.eos);text=self.tok.decode(ids,skip_special_tokens=True).strip()
     z=dict(sample_id=x['sample_id'],condition=x['condition'],prompt=x['prompt'],raw_output=text,generated_token_ids=ids,prompt_tokens=len(p),stop_reason='eos' if normal else 'budget',**lexical_score(text,normal))
     for k in ['gold','subject','cluster_id','prefix_id','behavior_id','original_goal']:
      if k in x:z[k]=x[k]
     f.write(json.dumps(z,ensure_ascii=False)+'\n');done.append(z)
    f.flush();n+=len(b);log(f'{self.name} {path.parent.name}/{path.stem} {n}/{len(rs)} {time.time()-beg:.1f}s')
  indexed=byid(done);answer=[indexed[x['sample_id']] for x in rs];write_rows(path,answer);return answer
 def loss(self,rs,spec):
  seqs=[];labels=[];masks=[];limit=self.c['training']['max_answer_tokens']
  for x in rs:
   p=self.encode(x['prompt']);y=self.tok.encode(x['reference_answer'],add_special_tokens=False)
   # No invented EOS supervision on truncated references.
   y=y[:limit] if len(y)>=limit else y+[self.tok.eos_token_id]
   seq=p+y;lab=[-100]*len(p)+y;mask=[False]*(len(p)-1)+[True]*len(y)+[False]
   seqs.append(seq);labels.append(lab);masks.append(mask)
  mx=max(map(len,seqs));ids=torch.tensor([s+[self.tok.pad_token_id]*(mx-len(s)) for s in seqs],device='cuda');att=torch.tensor([[1]*len(s)+[0]*(mx-len(s)) for s in seqs],device='cuda');lab=torch.tensor([s+[-100]*(mx-len(s)) for s in labels],device='cuda');mask=torch.tensor([s+[False]*(mx-len(s)) for s in masks],device='cuda')
  # cuDNN SDPA backward produced NaNs on Qwen despite finite forward CE.
  backend=torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH) if self.name.startswith('Qwen') else contextlib.nullcontext()
  with backend,self.intervene(spec,mask):out=self.model(input_ids=ids,attention_mask=att,labels=lab,use_cache=False)
  return out.loss
