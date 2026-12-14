"""Native Gemma Scope2 joint-format runtime; new-run assets only."""
from pathlib import Path
from types import SimpleNamespace
import os,json,hashlib,time,random
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer,Gemma3ForConditionalGeneration
from safetensors.torch import load_file
ROOT=Path('/home/hnyu/NeuroSep')
OUT=ROOT/'experiment/outputs/reviewer2_joint_format_v2_20261111'
MODEL=ROOT/'experiment/cache/models/gemma-3-4b-it'
TC_PATH=ROOT/'experiment/cache/v163/layer_17_width_65k_l0_big/params.safetensors'
LAYER=17
MATCH=21

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def tensor_hash(x):return hashlib.sha256(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');os.replace(tmp,p)
def atomic_torch(obj,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');torch.save(obj,tmp);os.replace(tmp,p)
def state_dict_cpu(tc):return {k:v.detach().cpu().clone() for k,v in tc.state_dict().items()}
def tc_hash(tc):
 h=hashlib.sha256()
 for k,v in sorted(tc.state_dict().items()):h.update(k.encode());h.update(bytes.fromhex(tensor_hash(v)))
 return h.hexdigest()
def setup(seed=42):
 torch.set_num_threads(4);random.seed(seed);torch.manual_seed(seed);torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
def chat(t,p,a=None):
 ms=[{'role':'user','content':p}]
 if a is not None:ms.append({'role':'assistant','content':a})
 return t.apply_chat_template(ms,tokenize=True,add_generation_prompt=a is None,return_dict=False)
def pad(t,seqs,device='cuda'):
 n=max(map(len,seqs));ids=torch.full((len(seqs),n),t.pad_token_id,dtype=torch.long,device=device);att=torch.zeros_like(ids)
 for i,x in enumerate(seqs):ids[i,n-len(x):]=torch.tensor(x,device=device);att[i,n-len(x):]=1
 return ids,att

class Transcoder(torch.nn.Module):
 def __init__(self,state=None,trainable=False):
  super().__init__();state=load_file(str(TC_PATH)) if state is None else state
  if 'state_dict' in state:state=state['state_dict']
  if 'tc' in state:state=state['tc']
  for k,v in state.items():
   if not isinstance(v,torch.Tensor):continue
   v=v.detach().float().cuda()
   if trainable and k in ('w_enc','w_dec','b_enc','b_dec'):self.register_parameter(k,torch.nn.Parameter(v))
   else:self.register_buffer(k,v)
  assert hasattr(self,'threshold') and not hasattr(self,'affine_skip_connection')
 def encode(self,x):
  pre=x.float()@self.w_enc+self.b_enc
  return torch.where(pre>self.threshold,torch.relu(pre),0.)
 def raw(self,x):return self.encode(x)@self.w_dec+self.b_dec
 def forward(self,x):return self.raw(x).to(x.dtype)

class Controller:
 def __init__(self,m,tc=None,indices=None):
  self.m=m;self.tc=tc;self.space='Z' if tc is not None else 'T';self.indices=indices.cuda().long() if indices is not None else None
  self.vector=None;self.boundaries=None;self.mask=None;self.generating=False;self.live=None;self.outer_active=False
  self.capture=False;self.last_dense=None;self.last_latent=None;self.capture_compare=False;self.compare=None
  self.audit_enabled=False;self.audit=[];self.mask_history=[];self.trace_masks=False
  eos=m.generation_config.eos_token_id;self.eos=eos if isinstance(eos,list) else [eos]
  self.handles=[m.register_forward_pre_hook(self.outer_pre,with_kwargs=True),m.register_forward_hook(self.outer_post),m.model.language_model.register_forward_pre_hook(self.inner_pre,with_kwargs=True),m.model.language_model.layers[LAYER].register_forward_hook(self.dense_hook),m.model.language_model.layers[MATCH].register_forward_hook(self.compare_hook)]
  if tc is not None:self.original_encode=tc.encode;tc.encode=self.encode
 def set_batch(self,boundaries):self.boundaries=torch.as_tensor(boundaries,dtype=torch.long,device=next(self.m.parameters()).device);self.generating=False;self.live=None
 def outer_pre(self,module,args,kwargs):self.compute_mask(args,kwargs);self.outer_active=True
 def outer_post(self,module,args,out):self.outer_active=False
 def inner_pre(self,module,args,kwargs):
  if not self.outer_active:self.compute_mask(args,kwargs)
 def compute_mask(self,args,kwargs):
  ids=kwargs.get('input_ids',args[0] if args else None);att=kwargs.get('attention_mask')
  b,n=ids.shape if ids is not None else kwargs['inputs_embeds'].shape[:2]
  assert att is None or (isinstance(att,torch.Tensor) and att.ndim==2)
  assert self.boundaries is not None and len(self.boundaries)==b,'set_batch(boundaries) required'
  total=att.shape[1] if att is not None else n
  pos=torch.arange(total-n,total,device=self.boundaries.device)
  self.mask=pos[None,:]>=self.boundaries[:,None]
  if att is not None:self.mask=self.mask & att[:,-n:].bool()
  if self.generating:
   if self.live is None:self.live=torch.ones(b,dtype=torch.bool,device=self.boundaries.device)
   elif ids is not None:self.live &= ~torch.isin(ids[:,-1],torch.tensor(self.eos,device=ids.device))
   self.mask &= self.live[:,None]
  if self.trace_masks:self.mask_history.append({'shape':[b,n],'total':total,'active':self.mask.sum(1).tolist(),'boundaries':self.boundaries.tolist()})
 def edit(self,x):
  if self.vector is None:return x
  assert self.mask.shape==x.shape[:2]
  if self.space=='Z':
   assert self.indices is not None
   old=x.index_select(-1,self.indices);new=torch.where(self.mask[...,None],(old+self.vector).clamp_min(0),old);out=x.index_copy(-1,self.indices,new)
   if self.audit_enabled:
    with torch.no_grad():
     d=(new-old)[self.mask]
     if len(d):
      sample=torch.linspace(0,len(d)-1,min(32,len(d)),device=d.device).long();self.audit.extend((d[sample]@self.tc.w_dec[self.indices]).norm(dim=-1).cpu().tolist())
   return out
  out=x+torch.where(self.mask[...,None],self.vector.to(x.dtype),torch.zeros((),device=x.device,dtype=x.dtype))
  if self.audit_enabled:
   with torch.no_grad():
    d=(out-x)[self.mask].float()
    if len(d):self.audit.extend(d[torch.linspace(0,len(d)-1,min(32,len(d)),device=d.device).long()].norm(dim=-1).cpu().tolist())
  return out
 def dense_hook(self,module,args,out):
  if self.capture:self.last_dense=out[:,-1]
  return self.edit(out) if self.space=='T' else out
 def encode(self,x):
  z=self.original_encode(x)
  if self.capture:self.last_latent=z[:,-1]
  return self.edit(z)
 def compare_hook(self,module,args,out):
  if self.capture_compare:self.compare=out
 def norm(self,v):return (v@self.tc.w_dec[self.indices]).norm() if self.space=='Z' else v.norm()
 def reset_generation(self):self.generating=True;self.live=None
 def audit_summary(self):
  x=torch.tensor(self.audit)
  return {'sampled_positions':len(x),'sampled_realized_norm_mean':float(x.mean()) if len(x) else None,'sampled_realized_norm_max':float(x.max()) if len(x) else None,'nominal_preclip_physical_norm':float(self.norm(self.vector).detach()) if self.vector is not None else 0.,'scope':'last prompt token inclusive and response; excludes padding and finished rows','sampling':'up to32 positions per forward, not token-weighted'}
 def close(self):
  for h in self.handles:h.remove()
  if self.tc is not None:self.tc.encode=self.original_encode

def load_model(which='T',seed=42,trainable=False):
 assert which in ('T','F','S');setup(seed)
 t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);t.padding_side='left'
 m=Gemma3ForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();m.requires_grad_(False)
 tc=None;pair=None;tc_source=None
 if which!='T':
  tc_source=TC_PATH if which=='F' else OUT/'tc'/str(seed)/'best_tc.pt'
  state=None if which=='F' else torch.load(tc_source,map_location='cpu',weights_only=True)
  tc=Transcoder(state,trainable);layer=m.model.language_model.layers[LAYER];layer.mlp=tc;layer.post_feedforward_layernorm=torch.nn.Identity();pair=SimpleNamespace(tc=tc)
 indices=torch.load(OUT/'support.pt',map_location='cpu',weights_only=True) if (OUT/'support.pt').exists() else None
 if isinstance(indices,dict):indices=indices['indices']
 c=Controller(m,tc,indices)
 return SimpleNamespace(t=t,m=m,tc=tc,pair=pair,c=c,which=which,seed=seed,device=next(m.parameters()).device,out=OUT,tc_source=tc_source)

def project(c,v,b):
 n=c.norm(v);assert bool(torch.isfinite(n)) and float(n.detach())>1e-12
 return v*(float(b)/n)
def direction_path(which,seed=42):return OUT/'directions'/('T.pt' if which=='T' else 'F.pt' if which=='F' else f'S_seed{seed}.pt')
def control_path(which,method,seed=42):return OUT/'controls'/f'{which}_{method}_seed{seed}'/'vector.pt'
def load_control(s,method,alpha=1,seed=None):
 seed=s.seed if seed is None else seed
 if method=='off':s.c.vector=None;return None
 pack=torch.load(direction_path(s.which,seed),map_location='cuda',weights_only=True);b=float(pack['b'])
 if method=='CAA':v=project(s.c,pack['raw'].float(),b)
 else:
  obj=torch.load(control_path(s.which,method,seed),map_location='cuda',weights_only=True);v=obj['vector'].float()
  assert abs(float(s.c.norm(v))-b)<=max(1e-4,b*1e-4)
 s.c.vector=v*float(alpha)
 return {'actual_alpha':float(alpha),'unit_tensor_sha256':tensor_hash(v),'applied_tensor_sha256':tensor_hash(s.c.vector),'unit_nominal_norm':float(s.c.norm(v)),'applied_nominal_norm':float(s.c.norm(s.c.vector)),'b':b,'trained_alpha':1 if method in ('SSV','OPIUM') else None,'projection':'CAA unit once; fitted vectors unchanged then multiply alpha once; clip realized norm differs'}

def _json_spans(text):
 """Value string payload spans, including escaped chars but excluding quotes."""
 decoder=json.JSONDecoder();i=0;spans=[];final=[]
 assert isinstance(json.loads(text),dict)
 while i<len(text):
  if text[i]!='"':i+=1;continue
  key,end=decoder.raw_decode(text,i);j=end
  while j<len(text) and text[j].isspace():j+=1
  if j<len(text) and text[j]==':':
   j+=1
   while text[j].isspace():j+=1
   value,k=decoder.raw_decode(text,j)
   assert key in ('solution','answer') and isinstance(value,str)
   spans.append((j+1,k-1))
   if key=='answer':final.append((j+1,k-1))
   i=k
  else:i=end
 assert len(spans)==2 and len(final)==1
 return spans,final

def _json_escape_spans(text,payload_spans):
 """Serialized JSON escapes are formatting, even inside solution payload."""
 escapes=[]
 for lo,hi in payload_spans:
  i=lo
  while i<hi:
   if text[i]!=chr(92):i+=1;continue
   assert i+1<hi
   size=6 if text[i+1]=='u' else 2
   assert i+size<=hi
   if size==6:assert all(c in '0123456789abcdefABCDEF' for c in text[i+2:i+6])
   else:assert text[i+1] in '"'+chr(92)+'/bfnrt'
   escapes.append((i,i+size));i+=size
 return escapes

def build_trajectory(t,rs,prompt_key='plain_prompt',answer_key='gold_json',device='cuda'):
 seqs=[];prelens=[];local=[];end_id=t.convert_tokens_to_ids('<end_of_turn>')
 assert end_id is not None and end_id!=t.unk_token_id
 for r in rs:
  pre=chat(t,r[prompt_key]);answer=r[answer_key];enc=t(answer,add_special_tokens=False,return_offsets_mapping=True)
  ans=enc['input_ids'];offs=enc['offset_mapping'];seq=pre+ans+[end_id]
  native=chat(t,r[prompt_key],answer)
  assert native[:len(seq)]==seq,(r['id'],'native completion prefix differs')
  spans,final=_json_spans(answer) if answer_key=='gold_json' else ([(0,len(answer))],[])
  escapes=_json_escape_spans(answer,spans) if answer_key=='gold_json' else []
  if answer_key!='gold_json':
   numeric=str(r['gold_numeric']);p=answer.rfind(numeric);assert p>=0,(r['id'],'final numeric absent');final=[(p,p+len(numeric))]
  content=[];structure=[];last=[];escape=[]
  for j,(a,b) in enumerate(offs):
   overlap=lambda ss:any(a<y and b>x for x,y in ss)
   is_escape=overlap(escapes)
   # Mixed tokens touching an escape are format-priority; numeric payload cannot be removed.
   content.append(overlap(spans) and not is_escape);last.append(overlap(final));escape.append(is_escape)
   structure.append(answer_key=='gold_json' and ((not overlap(spans) and b>a) or is_escape))
  assert any(last) and (any(structure) if answer_key=='gold_json' else True)
  assert all(not f or c for f,c in zip(last,content)),(r['id'],'final numeric escaped or removed from B')
  seqs.append(seq);prelens.append(len(pre));local.append((content,structure,last,escape))
 ids,att=pad(t,seqs,device);L=ids.shape[1];masks={k:torch.zeros((len(rs),L-1),dtype=torch.bool,device=device) for k in ('content_mask','structure_mask','answer_mask','final_answer_mask','eos_mask','escape_mask')};bounds=[]
 for i,(seq,p,(content,structure,last,escape)) in enumerate(zip(seqs,prelens,local)):
  offset=L-len(seq);start=offset+p-1;stop=L-1;bounds.append(start)
  masks['answer_mask'][i,start:stop]=True;masks['eos_mask'][i,L-2]=True
  for key,v in [('content_mask',content),('structure_mask',structure),('final_answer_mask',last),('escape_mask',escape)]:masks[key][i,start:start+len(v)]=torch.tensor(v,dtype=torch.bool,device=device)
  if answer_key=='gold_json':masks['structure_mask'][i,L-2]=True
 assert not bool((masks['content_mask'] & masks['structure_mask']).any())
 assert not bool((masks['final_answer_mask'] & ~masks['content_mask']).any())
 assert not bool((masks['escape_mask'] & ~masks['structure_mask']).any())
 if answer_key=='gold_json':assert not bool((masks['eos_mask'] & ~masks['structure_mask']).any())
 return {'ids':ids,'att':att,'input_ids':ids,'attention_mask':att,'boundaries':torch.tensor(bounds,device=device),'rows':rs,'sequences':seqs,**masks}

def cpu_mask_smoke(t):
 cases=[('no_escape','Ordinary reasoning.'),('quotes','She said '+chr(34)+'four'+chr(34)+'.'),('backslash','Path C:'+chr(92)+'math'+chr(92)+'sum'),('controls','first'+chr(10)+'second'+chr(9)+'tab'+chr(13)+chr(8)+chr(12)),('unicode','Pi '+chr(960)+' and '+chr(128512)),('slash','fraction 4/1')]
 records=[]
 for name,value in cases:
  text=json.dumps({'solution':value,'answer':'4'},ensure_ascii=name=='unicode',separators=(',',':'))
  if name=='slash':text=text.replace('/',chr(92)+'/')
  row={'id':'mask_fixture_'+name,'plain_prompt':'Compute two plus two.','gold_numeric':'4','gold_json':text,'gold_plain':'Final answer: 4'}
  bt=build_trajectory(t,[row],device='cpu');esc=int(bt['escape_mask'].sum());assert (esc>0)==(name!='no_escape')
  assert int(bt['eos_mask'].sum())==1 and bool(bt['structure_mask'][bt['eos_mask']].all())
  plain=build_trajectory(t,[row],answer_key='gold_plain',device='cpu');assert not bool(plain['structure_mask'].any()) and not bool(plain['escape_mask'].any())
  records.append({'id':row['id'],'serialized_gold_json':text,'structure_tokens':int(bt['structure_mask'].sum()),'escape_tokens':esc,'content_tokens':int(bt['content_mask'].sum()),'final_numeric_tokens':int(bt['final_answer_mask'].sum()),'EOS_in_A':True})
 result={'passed':True,'fixtures':records,'runtime_sha256':sha(__file__),'revision':'A=old structure union JSON escape-overlap tokens union EOS; B=old content minus escape-overlap; final numeric wholly B'};dump(OUT/'audits/runtime_mask_cpu.json',result);return result

def forward_hidden(s,batch,layer='final'):
 ids=batch.get('ids',batch.get('input_ids'));att=batch.get('att',batch.get('attention_mask'));s.c.set_batch(batch['boundaries']);s.c.capture_compare=layer!='final';s.c.compare=None
 s.c.compute_mask((),{'input_ids':ids,'attention_mask':att});s.c.outer_active=True
 try:out=s.m.model(input_ids=ids,attention_mask=att,use_cache=False,return_dict=True).last_hidden_state
 finally:s.c.outer_active=False
 if layer!='final':
  assert layer==MATCH and s.c.compare is not None;out=s.c.compare;s.c.compare=None;s.c.capture_compare=False
 return out

def logits_from_hidden(s,h):
 # ConditionalGeneration.forward uses this exact head; this checkpoint has no softcap.
 assert s.m.config.text_config.final_logit_softcapping is None
 return s.m.lm_head(h)
def format_loss(s,batch,reduction='mean'):
 h=forward_hidden(s,batch)[:,:-1];mask=batch['structure_mask'];targets=batch['ids'][:,1:];losses=[]
 for i in range(len(h)):
  assert bool(mask[i].any());x=logits_from_hidden(s,h[i,mask[i]]);losses.append(F.cross_entropy(x.float(),targets[i,mask[i]],reduction='mean'))
 vals=torch.stack(losses)
 return vals if reduction=='none' else vals.mean()

def masked_mse(h,reference,mask):
 vals=[]
 for i in range(len(h)):
  assert bool(mask[i].any());vals.append((h[i,:-1][mask[i]].float()-reference[i].to(h.device).float()).square().mean())
 return torch.stack(vals).mean()

@torch.no_grad()
def engineering_smoke():
 from evaluate import generate_batch
 fixtures=[{'id':f'engineering_fixture_{i}','plain_prompt':q,'format_prompt':q+' Return JSON with solution and answer.','gold_numeric':a,'gold_plain':'Calculation result.\nFinal answer: '+a,'gold_json':json.dumps({'solution':'Calculation result.','answer':a},separators=(',',':'))} for i,(q,a) in enumerate([('What is 2 + 2?','4'),('If I have three apples and buy two more apples, how many apples do I have?','5')])]
 s=load_model('T');cpu_mask_smoke(s.t);bt=build_trajectory(s.t,fixtures);h=forward_hidden(s,bt);s.c.set_batch(bt['boundaries']);native=s.m(input_ids=bt['ids'],attention_mask=bt['att'],use_cache=False).logits;head=logits_from_hidden(s,h);head_diff=float((head-native).abs().max());assert head_diff==0
 # The full teacher-forced mask starts at the position predicting first answer token.
 assert torch.equal(s.c.mask[:,:-1],bt['answer_mask']);assert not bool((bt['content_mask']&bt['structure_mask']).any())
 s.c.vector=torch.randn(2560,device='cuda')*.001;s.c.trace_masks=True
 direct=generate_batch(s,fixtures,initial=16,total=16);trace=s.c.mask_history.copy();s.c.mask_history=[]
 split=generate_batch(s,fixtures,initial=8,total=16);assert [r['token_ids'] for r in direct]==[r['token_ids'] for r in split]
 print('MASK_TRACE',json.dumps({'direct':trace,'split':s.c.mask_history}),flush=True)
 assert trace[0]['active']==[1,1] and all(all(a in (0,1) for a in x['active']) for x in trace[1:]);assert all(all(a in (0,1) for a in x['active']) for x in s.c.mask_history)
 s.c.close();del native,head,h,s;import gc;gc.collect();torch.cuda.empty_cache()
 f=load_model('F',trainable=True);x=torch.randn(2,3,2560,device='cuda',dtype=torch.bfloat16);pre=x.float()@f.tc.w_enc+f.tc.b_enc;official=(torch.where(pre>f.tc.threshold,pre.relu(),0.)@f.tc.w_dec+f.tc.b_dec).to(x.dtype)
 f.c.set_batch([2,2]);f.c.mask=torch.zeros((2,3),dtype=torch.bool,device='cuda');actual=f.tc(x);tc_diff=float((actual-official).abs().max());assert tc_diff==0
 assert all(getattr(f.tc,k).dtype==torch.float32 and getattr(f.tc,k).requires_grad for k in ('w_enc','w_dec','b_enc','b_dec'));assert not f.tc.threshold.requires_grad;assert isinstance(f.m.model.language_model.layers[LAYER].post_feedforward_layernorm,torch.nn.Identity)
 # Native equation and gate remain differentiable wrt four FP32 master arrays.
 with torch.enable_grad():
  bt=build_trajectory(f.t,fixtures[:1]);loss=format_loss(f,bt);loss.backward()
  grads={k:float(getattr(f.tc,k).grad.norm()) for k in ('w_enc','w_dec','b_enc','b_dec')};assert all(__import__('math').isfinite(v) and v>0 for v in grads.values())
 result={'passed':True,'native_head_max_abs':head_diff,'native_tc_equation_max_abs':tc_diff,'single_vs_split_generation_equal':True,'mask_includes_only_final_prompt_and_response':True,'TC_four_array_gradient_norms':grads,'TC_dtype':'FP32 masters and compute; BF16 output','threshold':'frozen original JumpReLU','fixtures':[r['id'] for r in fixtures],'runtime_sha256':sha(__file__),'controls_sha256':sha(Path(__file__).with_name('controls.py')),'evaluate_sha256':sha(Path(__file__).with_name('evaluate.py'))}
 dump(OUT/'audits/runtime_smoke.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 if args.smoke:engineering_smoke()
