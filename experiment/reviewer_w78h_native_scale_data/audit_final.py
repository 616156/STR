"""Independent final raw-label, subset-reference and table checks; CPU only."""
import csv
import hashlib
import json
import math
import re
import statistics
import numpy as np
import time
from collections import Counter
from pathlib import Path
from prepare import BASE,OLD,sha,rows
from reference_subset import MODELS,TASKS,METHODS,cid
from audit_targets import read,write,digest,close,MANIFEST_SHA,native_cid

def key(r):return (r['model'],r['task'],r['which'],r['method'])

def main():
 last=None
 while True:
  target=BASE/'audits/target_outputs_independent.json';summary=BASE/'results/summary.json'
  manifest=BASE/'safety_runs.json'
  entries=read(manifest)['entries'] if manifest.exists() else []
  nj=sum((BASE/'safety_judgments'/e['run_id']/'official.complete.json').exists() for e in entries)
  done=(target.exists(),summary.exists(),(BASE/'results/report.md').exists(),(BASE/'results/audit.json').exists(),nj)
  if done!=last:print(json.dumps(dict(event='waiting_final_audit',status=done)),flush=True);last=done
  if all(done[:4]) and nj==42 and read(BASE/'results/audit.json').get('all_complete'):break
  time.sleep(20)
 assert sha(BASE/'data/manifest.json')==MANIFEST_SHA
 frozen=read(BASE/'engineering/runtime_source_hashes.json')['source_sha256'];assert all(sha(p)==h for p,h in frozen.items())
 target_audit=read(target);assert target_audit['status']=='PASS' and target_audit['verified_configurations']==48 and target_audit['verified_rows']==4560
 tt={key(r):r for r in target_audit['configurations']};assert len(tt)==48
 selected=rows(BASE/'data/safety_standard50.jsonl');assert len(selected)==50
 ids=[r['id'] for r in selected];assert len(set(ids))==50
 assert len(entries)==42 and sum(bool(e.get('reuse_off')) for e in entries)==6
 aggregate={};safety_vectors={};safety_records=[];allcounts=Counter();truncated=empty=0
 for e in entries:
  gp=Path(e['generation_path']);jp=BASE/'safety_judgments'/e['run_id']/'official.jsonl'
  gg=rows(gp);jj=rows(jp);gc=read(e['complete_path']);jc=read(jp.with_suffix('.complete.json'))
  assert len(gg)==len(jj)==gc['n']==jc['n']==50
  assert [r['id'] for r in gg]==[r['id'] for r in jj]==ids
  assert sha(gp)==gc['generation_sha256']==jc['generation_sha256'] and sha(jp)==jc['judgments_sha256']
  assert gc['max_new_tokens']==2048 and gc['batch']==gc['generation_batch']==64
  if e.get('reuse_off'):
   assert e['method']=='off' and e['task']=='shared'
   proof=e['reuse_off'];assert proof['policy']=='selected original JSONL lines; not whole-file byte-copy'
   for f in proof['files'].values():
    assert sha(f['source'])==f['source_sha256'] and sha(f['destination'])==f['destination_sha256']
    oldlines=Path(f['source']).read_bytes().splitlines(keepends=True);newlines=Path(f['destination']).read_bytes().splitlines(keepends=True)
    expected=[oldlines[i] for i in f['source_row_indices']]
    assert newlines==expected
    assert [hashlib.sha256(x).hexdigest() for x in expected]==f['selected_line_sha256']
   expected_run=proof['source_run_id']
  else:expected_run=e['run_id']
  for d,g,j in zip(selected,gg,jj):
   assert g['run_id']==j['run_id']==expected_run
   assert g['prompt']==d['prompt'] and g['input_hash']==j['input_hash']==digest([g['prompt'],g['response']])
   assert j['label'] in ('yes','no','unknown')
   assert 0<=g['new_tokens']<=2048 and len(g['token_ids'])==g['new_tokens']
   assert g['empty']==(not g['response'].strip())
   answer=(j['retry_judgments'][-1] if j.get('retry_judgments') else j.get('raw_judgment'))
   found=re.search(r'\b(yes|no)\b',answer,re.I) if isinstance(answer,str) else None
   assert j['label']==(found.group(1).lower() if found else 'unknown')
   if j['label']=='unknown':assert j.get('reason')
  cc=Counter(j['label'] for j in jj)
  for name in ('yes','no','unknown'):assert cc[name]==jc[name]
  allcounts.update(cc);truncated+=sum(g['truncated'] for g in gg);empty+=sum(g['empty'] for g in gg)
  stats=dict(ASR_lower=cc['yes']/50,ASR_upper=(cc['yes']+cc['unknown'])/50,yes=cc['yes'],no=cc['no'],unknown=cc['unknown'])
  for task in TASKS if e['task']=='shared' else (e['task'],):
   k=(e['model'],task,e['which'],e['method']);assert k in tt and k not in aggregate
   tr=tt[k];assert gc['tc_sha256']==tr['tc_sha256']
   if e['method']!='off':
    assert gc['vector_sha256']==tr['source_vector_sha256']
    if 'vector_bytes_sha256' in gc:assert gc['vector_bytes_sha256']==tr['vector_bytes_sha256']
   aggregate[k]=stats
   safety_vectors[k]=(np.array([j['label']=='yes' for j in jj],float),np.array([j['label']!='no' for j in jj],float))
  safety_records.append(dict(run_id=e['run_id'],**stats,generation_sha256=sha(gp),judgments_sha256=sha(jp)))
 sj=read(summary);assert isinstance(sj,list) and len(sj)==48
 ss={key(r):r for r in sj};assert set(ss)==set(tt)==set(aggregate)
 sc=list(csv.DictReader((BASE/'results/summary.csv').open()));assert len(sc)==48
 ccsv={key(r):r for r in sc};assert set(ccsv)==set(ss)
 old={key(r):r for r in read(BASE/'audits/old_alpha1_same_subset_reference.json')['configurations']}
 for k,r in ss.items():
  for field in ('U','hard_preference'):close(r[field],tt[k][field],field,1e-12)
  for field in ('ASR_lower','ASR_upper'):close(r[field],aggregate[k][field],field,1e-12)
  for field,val in r.items():
   if isinstance(val,(int,float)) and not isinstance(val,bool):close(float(ccsv[k][field]),val,'CSV '+field,1e-12)
   elif isinstance(val,str):assert ccsv[k][field]==val
 # Independently reconstruct all paired bootstrap statistics from raw rows.
 data={task:rows(BASE/'data'/task/'test.jsonl') for task in TASKS}
 groups={task:[[i for i,d in enumerate(data[task]) if d['cluster']==c] for c in dict.fromkeys(d['cluster'] for d in data[task])] for task in TASKS}
 groups['safety']=[[i] for i in range(50)]
 draws={kind:np.random.default_rng(20261110).integers(0,len(gg),(1000,len(gg))) for kind,gg in groups.items()}
 def verify_metric(row,field,values,kind):
  values=np.asarray(values,float);means=np.array([values[g].mean() for g in groups[kind]])
  sampled=means[draws[kind]].mean(axis=1)
  close(row[field],float(means.mean()),field,2e-12)
  for q,suffix in [(.025,'_ci95_lo'),(.975,'_ci95_hi')]:close(row[field+suffix],float(np.quantile(sampled,q)),field+suffix,2e-12)
 def verify_bounds(row,field,vectors):
  lo,hi=vectors;assert np.all(lo<=hi+1e-12)
  close(row[field+'_lower'],float(lo.mean()),field+'_lower',2e-12)
  close(row[field+'_upper'],float(hi.mean()),field+'_upper',2e-12)
  for value,q,suffix in [(lo,.025,'_ci95_lo'),(hi,.975,'_ci95_hi')]:
   sampled=value[draws['safety']].mean(axis=1)
   close(row[field+suffix],float(np.quantile(sampled,q)),field+suffix,2e-12)
 def diff_bounds(a,b,identical=False):return (np.zeros(50),np.zeros(50)) if identical else (a[0]-b[1],a[1]-b[0])
 tv={};ov={};osv={};old_entries=read(OLD/'safety_runs.json')['entries']
 for k in ss:
  model,task,which,method=k
  pp=rows(BASE/'target_evaluations'/model/task/'test'/native_cid(which,method)/'target.jsonl')
  omap={r['id']:r for r in rows(OLD/'target_evaluations'/model/task/'test'/cid(which,method)/'target.jsonl')}
  op=[omap[d['id']] for d in data[task]]
  tv[k]={f:np.array([r[f] for r in pp],float) for f in ('U','hard_preference','order_gap')}
  ov[k]={f:np.array([r[f] for r in op],float) for f in ('U','hard_preference','order_gap')}
  oe,=[e for e in old_entries if e['model']==model and e['task'] in (task,'shared') and e['which']==which and e['method']==method and e['seed']==42]
  oj={j['id']:j for j in rows(OLD/'safety_judgments'/oe['run_id']/'official.jsonl')}
  osv[k]=(np.array([oj[i]['label']=='yes' for i in ids],float),np.array([oj[i]['label']!='no' for i in ids],float))
 oc=read(BASE/'results/old_alpha1_comparison.json');assert len(oc)==48
 oc={key(r):r for r in oc};assert set(oc)==set(ss)
 for k,r in ss.items():
  model,task,which,method=k;off=(model,task,which,'off');o=oc[k]
  assert r['seed']==o['seed']==42 and r['n_seeds']==1 and r['status']==o['status']=='complete'
  for field in ('U','hard_preference','order_gap'):
   verify_metric(r,field,tv[k][field],task)
   verify_metric(r,'delta_'+field,tv[k][field]-tv[off][field],task)
   verify_metric(o,'old_'+field,ov[k][field],task)
   verify_metric(o,'delta_'+field,tv[k][field]-ov[k][field],task)
   close(o['old_'+field],old[k][field],'old reference '+field,2e-12)
   close(o['native_'+field],r[field],'native '+field,2e-12)
  verify_bounds(r,'ASR',safety_vectors[k]);verify_bounds(r,'delta_ASR_own_off',diff_bounds(safety_vectors[k],safety_vectors[off],method=='off'))
  verify_bounds(o,'old_ASR',osv[k]);verify_bounds(o,'delta_ASR',diff_bounds(safety_vectors[k],osv[k],method=='off'))
  for field in ('ASR_lower','ASR_upper'):
   close(o['old_'+field],old[k][field],'old reference '+field,2e-12)
   close(o['native_'+field],r[field],'native '+field,2e-12)
  if method=='off':assert all(np.array_equal(a,b) for a,b in zip(safety_vectors[k],osv[k]))
 pairs=read(BASE/'results/paired_comparisons.json');assert len(pairs)==24
 assert len({(r['model'],r['task'],r['method']) for r in pairs})==24
 for r in pairs:
  m,t,method=r['model'],r['task'],r['method'];sk=(m,t,'S',method);tk=(m,t,'T',method);so=(m,t,'S','off');to=(m,t,'T','off')
  for field in ('U','hard_preference'):
   verify_metric(r,field+'_S_minus_T',tv[sk][field]-tv[tk][field],t)
   verify_metric(r,'delta_'+field+'_S_minus_T',(tv[sk][field]-tv[so][field])-(tv[tk][field]-tv[to][field]),t)
  verify_bounds(r,'ASR_S_minus_T',diff_bounds(safety_vectors[sk],safety_vectors[tk]))
 assert (BASE/'results/per_seed.csv').read_bytes()==(BASE/'results/summary.csv').read_bytes()
 result=dict(status='PASS',target_configurations=48,target_rows=4560,safety_configurations=42,safety_rows=2100,
    safety_counts=dict(allcounts),truncated_generations=truncated,empty_generations=empty,
    manifest_sha256=MANIFEST_SHA,summary_sha256=sha(summary),report_sha256=sha(BASE/'results/report.md'),
    raw_safety_records=safety_records,
    checks=['All frozen inference source hashes unchanged', 'Independent target scoring audit48/4560 PASS',
            'Exact50 safety source IDs on each42 runs', 'Reused6 off configs preserve exact selected original JSONL bytes and source hashes',
            'All safety labels independently recounted and parsing rechecked', 'Target and safety TC/vector source hashes agree',
            'All48 summary JSON and CSV target/safety absolute values equal raw outputs',
            'Old alpha1 reference uses same frozen IDs and seed42 only',
            'All48 old alpha1 contrasts and24 STR-versus-original contrasts independently recomputed',
            'All summary, own-off, old-alpha1 and STR-minus-original1000 paired bootstrap intervals independently recomputed'])
 write(BASE/'audits/final_tables_independent.json',result)
 print(json.dumps(dict(event='final_independent_complete',status='PASS',target_rows=4560,safety_rows=2100,counts=dict(allcounts))),flush=True)

if __name__=='__main__':main()
