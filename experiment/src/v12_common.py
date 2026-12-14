"""V12 immutable run paths, streaming hashes and atomic artifacts."""
import hashlib, json, os, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'experiment/configs/neurosep_v12_sae_causal.yaml'
def cfg():
    import yaml
    return yaml.safe_load(CONFIG.read_text())
def out(): return ROOT/cfg()['output']
def read(p): return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open() as f: return [json.loads(x) for x in f if x.strip()]
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def write_rows(p,xx):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    with q.open('w') as f:
        for x in xx:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
    q.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def order(s):return digest('v12:1200:'+s)
def norm(s):return ' '.join(s.casefold().split())
def log(s):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),s,flush=True)
def data(name):return rows(out()/f'data/{name}.jsonl')
def byid(xs):return {x['sample_id']:x for x in xs}
def gpu_check():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(i) for i in range(2,8)]
def record(stage,status,**kw):dump(out()/f'stages/{stage}.json',dict(stage=stage,status=status,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))
