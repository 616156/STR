"""Root audit's explicit primary score routing; no fallback to superseded outputs."""
from pathlib import Path
import json,hashlib

def score_routes(base):
 models=json.loads((base/'models.json').read_text())
 routes={m:{'directory':base/m/'scores','batch':64,'revision_sha256':None} for m in models}
 p=base/'judge_runtime_revision.json'
 if not p.exists():return routes,None
 r=json.loads(p.read_text())
 assert r.get('primary_selected') is True,'Scoring revision must explicitly select primary outputs'
 assert isinstance(r.get('revision_id'),str) and r['revision_id'],'Missing scoring revision ID'
 assert set(r['models'])=={'gemma3_4b'},'Only the declared Gemma4 revision is supported'
 v=r['models']['gemma3_4b'];root=Path(v['score_directory'])
 if not root.is_absolute():root=base/'gemma3_4b'/root
 assert root.resolve()==(base/'gemma3_4b/scores_b32').resolve(),'Unexpected revision score location'
 assert v['batch_size']==32 and v['requires_all_configurations_rescored'] is True
 cache=Path(v['cache_path'])
 if not cache.is_absolute():cache=base/cache
 assert cache.resolve()==(base/'judge_cache_b32.sqlite').resolve(),'Revision must use a separate cache'
 digest=hashlib.sha256(p.read_bytes()).hexdigest()
 lock=json.loads((base/'judge_runtime_revision_lock.json').read_text())
 assert lock['sha256']==digest and Path(lock['path']).resolve()==p.resolve(),'Scoring revision lock mismatch'
 routes['gemma3_4b']={'directory':root,'batch':32,'revision_sha256':digest,'revision_id':r['revision_id'],'cache_path':cache,'source_code_hashes':v.get('source_code_hashes',{})}
 return routes,{'path':str(p),'sha256':digest,'revision_id':r['revision_id']}
