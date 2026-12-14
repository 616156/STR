import os,sys,json,time,hashlib,contextlib,random
from pathlib import Path
import torch
from transformers import AutoTokenizer,Gemma3ForConditionalGeneration
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('NEUROSEP_V163_RUN',str(ROOT/'experiment/outputs/v16_pretrained_steering/v163_20260923')))
CACHE=ROOT/'experiment/cache/v163';MODEL=ROOT/'experiment/cache/models/gemma-3-4b-it'
TC_NAMES=['layer_17_width_16k_l0_big','layer_17_width_65k_l0_big','layer_17_width_65k_l0_big_affine']
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
def write(p,rs):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
def append(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for s in iter(lambda:f.read(8<<20),b''):h.update(s)
 return h.hexdigest()
def key(s):return hashlib.sha256(' '.join(s.lower().split()).encode()).hexdigest()
def log(x):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),x,flush=True)
def setup():
 assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(i) for i in range(2,8)]
 torch.set_num_threads(6);torch.manual_seed(42);random.seed(42);torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
def tokenizer():
 t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);t.padding_side='left';return t
def load_model():
 m=Gemma3ForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();m.requires_grad_(False);return m
def block(m):return m.model.language_model.layers[17]
def encode(t,p,a=None):
 messages=[{'role':'user','content':p}]
 if a is not None:messages.append({'role':'assistant','content':a})
 return t.apply_chat_template(messages,tokenize=True,add_generation_prompt=a is None,return_dict=False)

def special_ids(tok):
 """Transformers special-token map is narrower than the backend special-token list."""
 if not hasattr(tok,'_neurosep_special_ids'):
  tok._neurosep_special_ids=set(tok.all_special_ids)|{idx for idx,token in tok.added_tokens_decoder.items() if token.special}
 return tok._neurosep_special_ids

def assistant_content_end(tok,ids,prefix_length):
 end_id=tok.convert_tokens_to_ids('<end_of_turn>');assert end_id in special_ids(tok)
 return next(i for i in range(prefix_length,len(ids)) if ids[i]==end_id)
