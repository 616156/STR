from pathlib import Path
import os,json,hashlib,time,threading
ROOT=Path('/home/hnyu/NeuroSep');BASE=ROOT/'experiment/outputs/review_20261106/capability_preservation';OLD=ROOT/'experiment/outputs/v168_mmlu';CODE=ROOT/'experiment/review_capability_preservation'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).open() if x.strip()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);q=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def write(p,rs):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('w') as f:
  for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def log(x):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),x,flush=True)
