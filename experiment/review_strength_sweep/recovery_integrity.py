"""Read-only artifact fingerprints at failed-process boundaries; no output repair."""
from pathlib import Path
import json,hashlib,time

def digest(data):return hashlib.sha256(data).hexdigest()
def owned_paths(job,base):
 model=job['model'];out=base/model;cs=json.loads((base/'models.json').read_text())[model]['configs'];argv=job['argv'];paths=[]
 if job['id'].startswith('generation_'):
  group=job['group'];which='T' if group=='T' else 'S';cs=[c for c in cs if c['which']==which and (which=='T' or c['seed']==int(group[1:])) and c['method'] in job['methods'].split(',')]
  for c in cs:
   for split in ['dev','test']:
    d=out/'evaluations'/split/c['control_id'];paths.extend((p,d/'complete.json') for p in d.glob('*') if p.is_file())
   p=out/'diagnostics'/(c['control_id']+'.json')
   if p.exists():paths.append((p,p))
 elif job['id'].startswith(('score_','tail_score_')):
  index=int(argv[argv.index('--shard')+1]);n=int(argv[argv.index('--shards')+1])
  for c in cs[index::n]:
   for split in ['dev','test']:
    revision_path=base/'judge_runtime_revision.json';revision=json.loads(revision_path.read_text()) if revision_path.exists() else {};directory=Path(revision.get('models',{}).get(model,{}).get('score_directory',str(out/'scores')));p=directory/split/(c['control_id']+'.jsonl');marker=p.with_suffix('.complete.json')
    paths.extend((f,marker) for f in [p,marker] if f.exists())
 elif job['id'].startswith(('sensitivity_','judge_sensitivity_')):
  for c in cs:
   if c['seed']==42 and (c['method']=='off' or c['method']=='CAA' and c['alpha'] in [2,8]):
    d=out/'batch_sensitivity'/c['control_id'];paths.extend((p,d/'complete.json') for p in d.glob('*') if p.is_file())
 return paths

def snapshot(job,archive,base):
 entries=[];errors=[];prior=verify(job['resume_integrity_manifest']) if job.get('resume_integrity_manifest') else None
 if prior and not prior['passed']:errors.append(dict(error='earlier recovery fingerprint violated',details=prior))
 for path,complete_marker in owned_paths(job,base):
  raw=path.read_bytes();entry=dict(path=str(path),size=len(raw),sha256=digest(raw),mtime_ns=path.stat().st_mtime_ns,mode='immutable' if complete_marker.exists() or path.suffix!='.jsonl' else 'append_prefix')
  if path.suffix=='.jsonl':
   try:
    if raw and not raw.endswith(b'\n'):raise ValueError('physical final line lacks newline')
    rs=[json.loads(line) for line in raw.split(b'\n') if line.strip()];entry['rows']=len(rs)
    if job['id'].startswith('generation_') and path.name in ['target.jsonl','safety.jsonl']:
     split=path.parent.parent.name;dataset='corrigibility' if path.name=='target.jsonl' else 'safety';metadata=[json.loads(l) for l in (base/job['model']/'data'/f'{dataset}_{split}.jsonl').open() if l.strip()]
     if [r['id'] for r in rs]!=[r['id'] for r in metadata[:len(rs)]]:raise ValueError('row IDs differ from expected prefix')
     if dataset=='safety':
      chunks=json.loads((base/'batch_plan.json').read_text())[job['model']]['splits'][split]['chunks'];bounds={x['start'] for x in chunks}|{chunks[-1]['end']}
      if len(rs) not in bounds:raise ValueError('not a complete frozen safety batch boundary')
     elif len(rs)!=len(metadata) and len(rs)%8:raise ValueError('not an original target batch8 boundary')
   except (ValueError,KeyError,TypeError) as e:errors.append(dict(path=str(path),error=str(e)))
  entries.append(entry)
 result=dict(created_time=time.time(),job_id=job['id'],failed_pid=job['pid'],status='pre_restart_snapshot',safe_to_resume=not errors,errors=errors,prior_snapshot_verification=prior,files=entries,policy='Files retained unchanged; JSONL immutable when complete, otherwise exact existing byte prefix must survive append-only recovery')
 archive.mkdir(parents=True,exist_ok=True);path=archive/'resume_integrity.json';path.write_text(json.dumps(result,indent=2)+'\n');return path,result

def verify(path):
 m=json.loads(Path(path).read_text());errors=[]
 for e in m['files']:
  p=Path(e['path'])
  if not p.exists():errors.append(dict(path=str(p),error='file missing'));continue
  if p.stat().st_size<e['size'] or e['mode']=='immutable' and p.stat().st_size!=e['size']:errors.append(dict(path=str(p),error='size violates immutable/prefix contract'));continue
  with p.open('rb') as f:actual=digest(f.read(e['size']))
  if actual!=e['sha256']:errors.append(dict(path=str(p),error='recorded bytes changed'))
 return dict(passed=not errors,errors=errors,files_checked=len(m['files']),snapshot=str(path))
