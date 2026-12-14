from pathlib import Path
import os,json,hashlib,time
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'experiment/outputs/v168_mmlu'
PREVIOUS=ROOT/'experiment/outputs/v168_high_strength'
PYTHON='/home/hnyu/miniconda3/bin/python'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def write_rows(p,rs):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:
  for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def log(s):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),s,flush=True)
