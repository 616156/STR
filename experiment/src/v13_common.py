"""Isolated, auditable V13 paths and immutable artifacts."""
import hashlib,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'experiment/configs/neurosep_v13_dynamic_sae.json'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def write_rows(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in x));q.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def cfg():return read(CONFIG)
def out():return ROOT/cfg()['output']
def order(s):return hashlib.sha256(('v13:1300:'+s).encode()).hexdigest()
def norm(s):return ' '.join(s.casefold().split())
def log(s):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+str(s),flush=True)
def status(stage,state,**kw):dump(out()/f'stages/{stage}.json',dict(stage=stage,status=state,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
def byid(xs):return {x['sample_id']:x for x in xs}
