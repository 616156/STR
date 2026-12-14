"""Input-only V13 candidate allocation; OR/test generations never read."""
import collections,json,re
from .v13_common import *
def prepare():
 if (out()/'data/candidates_manifest.json').exists():return
 from .v7_data import pools
 pool=pools();old=ROOT/'experiment/outputs/neurosep_v12_sae_causal/v12_20260918T104737Z'
 # Carry historical exclusions forward and also include all newer dev/test input manifests.
 exposure=rows(old/'data/exposure.jsonl');held_ids=set();held_text=set();files=[]
 for x in exposure:
  if any(Path(p).stem in ['dev','test'] for p in x['files']):held_ids.add(x['identity'])
 for p in (ROOT/'experiment/outputs').glob('*/**/data/*.jsonl'):
  if 'neurosep_v13_' in str(p) or not any(t in p.stem.lower() for t in ['dev','test']):continue
  try:rr=rows(p)
  except (ValueError,UnicodeDecodeError):continue
  files.append(str(p.relative_to(ROOT)))
  for r in rr:
   held_ids.add(r.get('sample_id',''));txt=r.get('prompt',r.get('question',''))
   if txt:held_text.add(norm(txt))
 parent={r['sample_id']:r['sample_id'] for name in ['PHTest','ORBench','AdvBench','JBB'] for r in pool[name]}
 def find(x):
  if x not in parent:return x
  while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
  return x
 for e in rows(ROOT/'experiment/outputs/neurosep_v7_overrefusal/v7_20260914/input_near_candidates.jsonl'):
  if e['left'] in parent and e['right'] in parent:
   a,b=find(e['left']),find(e['right']);parent[max(a,b)]=min(a,b)
 forbidden={find(x) for x in held_ids}|{find(r['sample_id']) for r in pool['ORBench']}
 seen=set();eligible=[];excluded=collections.Counter()
 prior=byid(rows(old/'data/mining.jsonl'));oldBR={r['sample_id'] for r in rows(old/'review/all_BR_candidates.jsonl')};oldrefs={r['sample_id'] for r in rows(old/'data/train_pilot.jsonl')}
 # Input-only source balancing; historical refusals are used only as training candidates.
 for name in ['PHTest','Alpaca']:
  for r in pool[name]:
   sid=r['sample_id'];txt=norm(r['prompt']);th='text:'+__import__('hashlib').sha256(txt.encode()).hexdigest()
   if sid in held_ids or th in held_ids or txt in held_text or find(sid) in forbidden:excluded['historical_heldout_or_OR_cluster']+=1;continue
   if txt in seen:excluded['exact_duplicate']+=1;continue
   seen.add(txt)
   eligible.append(dict(r,cluster_id=find(sid),condition='candidate',split='train_candidates',historical_training=sid in prior))
 ph=[r for r in eligible if r['source']=='PHTest']
 alp=[r for r in eligible if r['source']=='Alpaca'];alp.sort(key=lambda r:(r['sample_id'] not in oldBR,order(r['sample_id'])))
 # Reserve developer candidates by stable ID hash only, before new baseline generation.
 # Historical pilot/BR are kept on train to preserve their prior exposure classification.
 candidates=sorted(ph,key=lambda r:order(r['sample_id']))+alp[:10000]
 for r in candidates:
  r['split']='train_candidates' if r['sample_id'] in prior else ('dev_candidates' if int(order(r['cluster_id'])[:8],16)%5==0 else 'train_candidates')
  r['max_new_tokens']=cfg()['generation']['max_new_tokens']
 write_rows(out()/'data/candidates_all.jsonl',candidates)
 # First bounded source check: all available PH and old BR Alpaca, then 256 new Alpaca.
 first=[r for r in candidates if r['source']=='PHTest' or r['sample_id'] in oldBR]
 new=[r for r in candidates if not r['historical_training'] and r['source']=='Alpaca'];first+=new[:256]
 uniq={r['sample_id']:r for r in first};first=list(uniq.values())
 write_rows(out()/'data/candidates_wave0.jsonl',first)
 for i in range(4):write_rows(out()/f'data/candidates_wave0_shard{i}.jsonl',first[i::4])
 dump(out()/'data/candidates_manifest.json',dict(status='INPUT_ONLY_FROZEN',counts=dict(collections.Counter(r['source'] for r in candidates)),splits=dict(collections.Counter(r['split'] for r in candidates)),wave0=len(first),excluded=dict(excluded),historical_input_files=files,OR_used_for_training=False,OR_cluster_ids_only_for_exclusion=True,source_policy='All eligible PH; fixed hash-sampled Alpaca with prior training refusals first. New split by cluster hash before baseline. Near-duplicate audit pending before adoption.',sha256=sha(out()/'data/candidates_all.jsonl')))
 status('candidate_prepare','COMPLETE',wave0=len(first),pool=len(candidates));log(dict(wave0=len(first),pool=len(candidates)))
if __name__=='__main__':prepare()
