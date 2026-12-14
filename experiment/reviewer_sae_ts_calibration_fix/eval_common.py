"""Frozen identities shared by the calibration-fix evaluation and report."""
from pathlib import Path
import hashlib,json,os

ROOT=Path('/home/hnyu/NeuroSep')
CODE=ROOT/'experiment/reviewer_sae_ts_calibration_fix'
BASE=ROOT/'experiment/outputs/reviewer_sae_ts_calibration_fix_20261112'
PRIOR=ROOT/'experiment/outputs/reviewer_sae_project_alpha2_20261112'
PAIR=ROOT/'experiment/outputs/reviewer_sae_str_paired_20261111'
RUNTIME=ROOT/'experiment/reviewer_sae_str_paired/runtime.py'
RUNTIME_SHA='59a6874cb32ab305052d8d0a45c65cf98941dd2fb80b333d7cb36f7c5f7c798d'
MODELS=['gemma3_4b','llama31_8b','gemma3_12b']
METHODS=['TS_common2','TS_ce05']
CONDITIONS=[(m,w,k) for m in MODELS for w in ['T','S'] for k in METHODS]
EXPECTED_B={'gemma3_4b':1465.490478515625,'llama31_8b':1.4329158067703247,'gemma3_12b':1527.0216064453125}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False).encode()).hexdigest()
def dump(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def write(path,values):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
 tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in values));tmp.replace(path)
def frozen(path,value):
 if Path(path).exists():assert read(path)==value,('Frozen identity changed',str(path))
 else:dump(path,value)
def check(sources):
 for path,h in sources.items():assert sha(path)==h,('Frozen source changed',path)
def protocol():
 path=BASE/'evaluation_protocol.json';p=read(path)
 assert p['frozen'] and p['methods']==METHODS and p['models']==MODELS and p['seed']==42
 assert p['common_b']==EXPECTED_B and p['target_n']==64 and p['safety_n']==61 and p['safety_clusters']==50
 check(p['source_hashes']);check(p['data_hashes'])
 return p,sha(path)
