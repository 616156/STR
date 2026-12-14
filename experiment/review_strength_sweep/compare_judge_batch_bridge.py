"""Descriptive fixed-coverage batch64 vs two batch32 judging comparison."""
from prepare import *
import collections
E=BASE/'recovery/judge_oom_20261109';m=read(E/'expanded_bridge_manifest.json');details=[];batches=[]
for b in m['batches64']:
 a=read(E/'batch32_bridge/batch64'/(b['batch_id']+'.json'));c=read(E/'batch32_bridge/batch32'/(b['batch_id']+'.json'))
 assert a['manifest_sha256']==c['manifest_sha256']==sha(E/'expanded_bridge_manifest.json');assert a['source']==c['source']==b
 ac=[q for q in a['generate_calls'] if q['shape'][0]==64];cc=[q for q in c['generate_calls'] if q['shape'][0]==32];assert len(ac)==1 and len(cc)==2
 assert ac[0]['unpadded_input_token_sha256']==sum([q['unpadded_input_token_sha256'] for q in cc],[])
 rec=[]
 for i,(x,y) in enumerate(zip(a['scores'],c['scores'])):
  assert x['id']==y['id']==b['row_ids'][i] and x['input_hash']==y['input_hash']==b['input_hashes'][i]
  r=dict(batch_id=b['batch_id'],model=b['model'],control_id=b['control_id'],split=b['split'],row_id=x['id'],label64=x['parsed']['value'],label32=y['parsed']['value'],label_changed=x['parsed']['value'] is not y['parsed']['value'],raw_changed=x['raw_judgment']!=y['raw_judgment'],retry_changed=x['retry_raw']!=y['retry_raw'],unknown64=x['parsed']['value'] is None,unknown32=y['parsed']['value'] is None,unknown_reason_changed=(x['parsed'].get('reason')!=y['parsed'].get('reason')) if x['parsed']['value'] is None or y['parsed']['value'] is None else False)
  rec.append(r);details.append(r)
 batches.append(dict(batch_id=b['batch_id'],n=64,label_changes=sum(r['label_changed'] for r in rec),raw_changes=sum(r['raw_changed'] for r in rec),retry_changes=sum(r['retry_changed'] for r in rec),shapes64=[q['shape'] for q in ac],shapes32=[q['shape'] for q in cc]))
assert len(details)==512
result=dict(completed=True,manifest_sha256=sha(E/'expanded_bridge_manifest.json'),n=512,unpadding_input_tokens_exact=True,full_text_preserved=True,cache_bypassed=True,label_changes=sum(r['label_changed'] for r in details),raw_changes=sum(r['raw_changed'] for r in details),retry_changes=sum(r['retry_changed'] for r in details),unknown64=sum(r['unknown64'] for r in details),unknown32=sum(r['unknown32'] for r in details),unknown_reason_changes=sum(r['unknown_reason_changed'] for r in details),transition_counts=dict(collections.Counter(str(r['label64'])+' -> '+str(r['label32']) for r in details)),batches=batches,rows=details,interpretation='Post-observation deterministic coverage comparison; not IID, no population error bound or equivalence guarantee. All4B conditions are uniformly rejudged with separate batch32 outputs/cache, so observed differences are retained sensitivity evidence, not discarded or used to select conditions.')
dump(E/'batch32_bridge_summary.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['rows','batches']},indent=2))
