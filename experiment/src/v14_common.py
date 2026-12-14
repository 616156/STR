import json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiment/outputs/neurosep_v14_multimodel/v14_20260922'
CONFIG=ROOT/'experiment/configs/neurosep_v14_multimodel.json'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).open() if x.strip()]
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def write_rows(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in x));q.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def key(x):return hashlib.sha256(('v14:42:'+x).encode()).hexdigest()
def cfg():return read(CONFIG)
def data(s):return rows(OUT/f'data/{s}.jsonl')
def modeldir(m):return OUT/m
def log(s):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+str(s),flush=True)
def byid(xs):return {x['sample_id']:x for x in xs}
