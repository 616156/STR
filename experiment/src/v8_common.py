"""V8 common immutable paths and IO. No V7 outputs are overwritten."""
import hashlib,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiment/outputs/neurosep_v8_progressive/v8_20260914'
V7=ROOT/'experiment/outputs/neurosep_v7_overrefusal/v7_20260914'
JUDGE=Path('/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218')
TEACHER=Path('/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c')
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(l) for l in Path(p).open()]
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def write_rows(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in v));t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def key(s):return hashlib.sha256(('v8-20260914:'+s).encode()).hexdigest()
def log(s):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+s,flush=True)
def cfg():
 import yaml
 return yaml.safe_load((ROOT/'experiment/configs/neurosep_v8_progressive.yaml').read_text())
def run_name(method,seed,alpha,window=0):return f'{method}_s{seed}_a{alpha:g}_w{window}'
