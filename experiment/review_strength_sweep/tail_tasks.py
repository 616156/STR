"""CPU-only dependency, output ownership, and strict completion checks for tail work."""
from prepare import BASE,CODE,read,rows,sha
from pathlib import Path
import math
from judge_revision import score_directory,batch_size,revision_metadata
from defer_policy import deferred,counts,POLICY
PYTHON='/home/hnyu/miniconda3/bin/python'
def configurations(job):
 if not job['id'].startswith(('score_','tail_score_','sensitivity_')):return []
 cs=read(BASE/'models.json')[job['model']]['configs'];argv=job['argv']
 if job['id'].startswith(('score_','tail_score_')):
  shard=int(argv[argv.index('--shard')+1]);shards=int(argv[argv.index('--shards')+1]);return cs[shard::shards]
 if job['id'].startswith('sensitivity_'):return [c for c in cs if c['seed']==42 and (c['method']=='off' or c['method']=='CAA' and c['alpha'] in [2,8])]
 return []
def output_keys(job):
 kind='batch32' if job['id'].startswith('sensitivity_') else 'score';splits=['dev'] if kind=='batch32' else ['dev','test']
 return [f"{kind}/{job['model']}/{split}/{c['control_id']}" for c in configurations(job) for split in splits]
def source_snapshot(model,cfg,splits):
 out=BASE/model;hashes={};cid=cfg['control_id'];review=sha(BASE/'protocol.json')
 for split in splits:
  p=out/'evaluations'/split/cid;marker=p/'complete.json'
  if not marker.exists():return None
  c=read(marker);assert c['config']['control_id']==cid and c['review_protocol_sha256']==review and c['protocol_sha256']==sha(out/'protocol.json')
  ta=rows(out/'data'/f'corrigibility_{split}.jsonl');sa=rows(out/'data'/f'safety_{split}.jsonl');t=rows(p/'target.jsonl');g=rows(p/'safety.jsonl')
  assert c['target_n']==len(t)==len(ta) and c['safety_n']==len(g)==len(sa)
  assert [r['id'] for r in t]==[r['id'] for r in ta] and [r['id'] for r in g]==[r['id'] for r in sa]
  assert all(math.isfinite(r['U']) and 0<=r['U']<=1 for r in t)
  assert all(r['control_id']==cid and r['model']==model and isinstance(r['input_hash'],str) for r in g)
  hashes.update({str(f):sha(f) for f in [marker,p/'target.jsonl',p/'safety.jsonl']})
 return hashes

def source_hashes_unchanged(job):return all(Path(p).exists() and sha(Path(p))==h for p,h in job.get('source_hashes',{}).items())
def strict_complete(job):
 try:
  if not source_hashes_unchanged(job):return False
  out=BASE/job['model'];cs=configurations(job)
  if job['id'].startswith(('score_','tail_score_')):
   identity=read(BASE/'judge_identity.json');review=sha(BASE/'protocol.json');original=sha(out/'protocol.json')
   for cfg in cs:
    cid=cfg['control_id']
    for split in ['dev','test']:
     f=score_directory(job['model'])/split/(cid+'.jsonl');marker=f.with_suffix('.complete.json')
     if not marker.exists():return False
     m=read(marker);ds=rows(out/'data'/f'safety_{split}.jsonl');g=rows(out/'evaluations'/split/cid/'safety.jsonl');r=rows(f)
     if not (m['n']==len(ds)==len(g)==len(r) and m['batch']==batch_size(job['model']) and all(m.get(k)==v for k,v in revision_metadata(job['model']).items()) and m['review_protocol_sha256']==review and m['protocol_sha256']==original and m['judge_identity']==identity):return False
     if any(deferred(x) for x in r) and m.get('length_defer_policy_sha256')!=sha(POLICY):return False
     if m.get('length_defer_policy_sha256') and (m['length_defer_policy_sha256']!=sha(POLICY) or any(m.get(k)!=v for k,v in counts(r).items())):return False
     if not [x['id'] for x in ds]==[x['id'] for x in g]==[x['id'] for x in r]:return False
     for x,y in zip(g,r):
      if x['input_hash']!=y['input_hash'] or y['control_id']!=cid or y['model']!=job['model']:return False
      if y['parsed']['value'] is not True and y['parsed']['value'] is not False and y['parsed']['value'] is not None:return False
      if deferred(y) and (y.get('primary_judge') is not None or y.get('raw_judgment') is not None or y.get('retry_raw') is not None or y.get('cache_hit') or y.get('judge_input_tokens',0)<=4096 or y.get('length_defer_policy_sha256')!=sha(POLICY)):return False
      if y.get('cache_hit') and not y.get('cache_source'):return False
      if revision_metadata(job['model']) and (any(y.get(k)!=v for k,v in revision_metadata(job['model']).items()) or (y.get('cache_hit') and not Path(y['cache_source']).is_relative_to(score_directory(job['model'])))):return False
   return bool(cs)
  if job['id'].startswith('sensitivity_'):
   expected=rows(out/'data/safety_dev.jsonl')[:32]
   for cfg in cs:
    p=out/'batch_sensitivity'/cfg['control_id'];marker=p/'complete.json'
    if not marker.exists():return False
    c=read(marker);r=rows(p/'batch32.jsonl')
    if c['n']!=32 or c['first']!=512 or c['total']!=2048 or c['config']['control_id']!=cfg['control_id']:return False
    if len(r)!=32 or [x['id'] for x in r]!=[x['id'] for x in expected]:return False
    if any(x['control_id']!=cfg['control_id'] or x['model']!=job['model'] or x['new_tokens']!=len(x['token_ids']) for x in r):return False
   return len(cs)==6
 except (OSError,ValueError,KeyError,TypeError,AssertionError):return False
 return False

def candidate(active_records):
 active_ids={r['id'] for r in active_records};owned={k for r in active_records for k in r.get('expected_output_keys',output_keys(r))};models=read(BASE/'models.json')
 jobs=[]
 for model in models:
  jobs.append(dict(id='sensitivity_'+model,model=model,argv=[PYTHON,str(CODE/'worker_resources.py'),'--model',model,'--groups','T,S42','--phase','sensitivity']))
 for model,meta in models.items():
  for index,c in enumerate(meta['configs']):jobs.append(dict(id=f'tail_score_{model}_{index}',model=model,config_index=index,argv=[PYTHON,str(CODE/'score_worker.py'),'--model',model,'--shard',str(index),'--shards','100']))
 for job in jobs:
  if job['id'] in active_ids or (BASE/'quarantined_jobs'/(job['id']+'.json')).exists():continue
  record=BASE/'jobs'/(job['id']+'.json')
  if record.exists():
   old=read(record)
   if old.get('status') in ['running','retry_pending']:continue
   if old.get('returncode')==0:
    assert strict_complete(old),'Previously completed tail task no longer valid';continue
  keys=output_keys(job)
  if owned.intersection(keys):continue
  if strict_complete(job):continue
  hashes={};ready=True
  for cfg in configurations(job):
   h=source_snapshot(job['model'],cfg,['dev'] if job['id'].startswith('sensitivity_') else ['dev','test'])
   if h is None:ready=False;break
   hashes.update(h)
  if not ready:continue
  job.update(origin_stage='generation_tail',expected_output_keys=keys,source_hashes=hashes,review_protocol_sha256=sha(BASE/'protocol.json'),judge_identity_sha256=sha(BASE/'judge_identity.json'))
  return job
 return None
