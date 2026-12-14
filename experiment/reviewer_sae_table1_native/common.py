"""Shared bindings; load under a private module name to preserve historical common."""
from pathlib import Path
import hashlib,importlib.util,json,os,time
ROOT=Path('/home/hnyu/NeuroSep')
CODE=ROOT/'experiment/reviewer_sae_table1_native'
BASE=ROOT/'experiment/outputs/reviewer_sae_table1_native_20261112'
PAIR=ROOT/'experiment/outputs/reviewer_sae_str_paired_20261111'
MODELS=('gemma3_4b','llama31_8b','gemma3_12b')
ORIGINAL={MODELS[0]:ROOT/'experiment/outputs/v167_supervised_tc/v167_20260924',MODELS[1]:ROOT/'experiment/outputs/v168_cross_model/llama31_8b',MODELS[2]:ROOT/'experiment/outputs/v168_cross_model/gemma3_12b'}
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in x));q.replace(p)
def log(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
def verify_protocol():
 p=read(BASE/'protocol.json');assert p['frozen'] and p['seed']==42
 for name,h in p['source_hashes'].items():assert sha(name)==h,('source changed',name)
 for name,h in p['data_hashes'].items():assert sha(BASE/'data'/name)==h,('data changed',name)
 return p

def Runtime(key):
 assert key in MODELS
 path=ROOT/'experiment/reviewer_sae_str_paired/runtime.py'
 spec=importlib.util.spec_from_file_location('_table1_paired_runtime',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 r=mod.Runtime(key,which='T',seed=42,task='corrigibility')
 assert Path(r.meta['original_source'])==ORIGINAL[key]
 r.train_data=rows(BASE/'data/target_train.jsonl')
 r.tune_data=rows(BASE/'data/target_tune.jsonl')
 # No pilot dev/test is used by this experiment.
 r.dev_data=[];r.test_data=[]
 r.assert_binding();return r
