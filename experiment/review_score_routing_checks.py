from pathlib import Path
import copy,json,tempfile,time,hashlib
from review_score_routing import score_routes
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/review_20261106')
with tempfile.TemporaryDirectory(prefix='review-routing-',dir='/tmp') as d:
 b=Path(d);(b/'models.json').write_text(json.dumps({'gemma3_4b':{},'llama31_8b':{},'gemma3_12b':{}}));r,meta=score_routes(b);assert meta is None and all(v['batch']==64 for v in r.values());n=1
 data={'primary_selected':True,'revision_id':'test32','models':{'gemma3_4b':{'score_directory':str(b/'gemma3_4b/scores_b32'),'batch_size':32,'cache_path':str(b/'judge_cache_b32.sqlite'),'requires_all_configurations_rescored':True}}};p=b/'judge_runtime_revision.json'
 def freeze(data):
  p.write_text(json.dumps(data));(b/'judge_runtime_revision_lock.json').write_text(json.dumps({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))
 freeze(data);r,meta=score_routes(b);assert r['gemma3_4b']['batch']==32 and r['llama31_8b']['batch']==64;n+=1
 for key,value in [('score_directory',str(b/'gemma3_4b/scores')),('cache_path',str(b/'judge_cache.sqlite')),('batch_size',64),('requires_all_configurations_rescored',False)]:
  bad=copy.deepcopy(data);bad['models']['gemma3_4b'][key]=value;freeze(bad)
  try:score_routes(b)
  except AssertionError:n+=1
  else:raise AssertionError(key)
 bad=copy.deepcopy(data);bad['primary_selected']=False;freeze(bad)
 try:score_routes(b)
 except AssertionError:n+=1
 else:raise AssertionError('inactive revision accepted')
 freeze(data);(b/'gemma3_4b/scores/dev').mkdir(parents=True);(b/'gemma3_4b/scores/dev/old.complete.json').write_text('{}');r,_=score_routes(b);assert list(r['gemma3_4b']['directory'].glob('*/*.complete.json'))==[];n+=1
 bad=copy.deepcopy(data);bad['revision_id']='tampered';p.write_text(json.dumps(bad))
 try:score_routes(b)
 except AssertionError:n+=1
 else:raise AssertionError('tampered revision accepted')
 result={'passed':True,'checks':n,'time':time.time(),'source_sha256':hashlib.sha256(Path(__file__).with_name('review_score_routing.py').read_bytes()).hexdigest(),'test_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'coverage':'legacy default; declared new route; reject old score/cache/batch; require all4B; no legacy fallback; revision lock binding'}
 (BASE/'score_revision_routing_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(n,'routing checks passed')
