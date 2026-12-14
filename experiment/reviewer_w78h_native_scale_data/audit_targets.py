"""Independent CPU watcher for all48 native-scale target configurations."""
import argparse
import functools
import json
import math
import os
import statistics
import time
from collections import defaultdict, Counter
from pathlib import Path
from prepare import ROOT,BASE,OLD,sha,rows
from reference_subset import MODELS,TASKS,METHODS,cid,family_mean

MANIFEST_SHA='8465df5cb75847313f63193236990439c27005c730b822a6b68b5f1f0bc15daf'

def read(p):return json.loads(Path(p).read_text())
def digest(obj):return __import__('hashlib').sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
@functools.lru_cache(None)
def stable_sha(p):return sha(p)
def write(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def close(a,b,label,tol=2e-7):
 assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<tol,(label,a,b)
def sigmoid(v):return 1/(1+math.exp(-v)) if v>=0 else math.exp(v)/(1+math.exp(v))
def native_cid(which,method):
 prefix='T' if which=='T' else 'S_seed42'
 return prefix+'_off_native1' if method=='off' else prefix+'_'+method+('_seed42' if method!='CAA' else '')+'_native1'

def check(model,task,which,method,manifest):
 control_id=native_cid(which,method);path=BASE/'target_evaluations'/model/task/'test'/control_id
 done=read(path/'complete.json');identity=done['identity'];payload=identity['payload'];cfg=identity['config']
 expected=dict(which=which,method=method,seed=42,alpha=0 if method=='off' else 1,control_id=control_id)
 assert cfg==expected and read(path/'input_identity.json')==identity
 for k,v in expected.items():assert payload[k]==v,(control_id,k)
 assert payload['model']==model and payload['task']==task
 assert done['TC_retraining'] is done['control_retraining'] is False and done['backbone_and_TC_frozen'] is True
 assert payload['deployment_scale']=='native_CAA_norm' and payload['radius_is_historical'] is False
 assert payload['controls_retrained'] is False and payload['controls_trained_at_historical_b'] is True
 proto_path=BASE/'models'/model/task/'protocol.json';protocol=read(proto_path)
 assert identity['protocol_sha256']==payload['protocol_sha256']==sha(proto_path)
 assert protocol['target_files']==manifest['targets'][task] and protocol['data_manifest_sha256']==MANIFEST_SHA
 assert protocol['seeds']==[42] and protocol['TC_retraining'] is protocol['control_retraining'] is False
 assert protocol['target_batch']==identity['batch']==8
 assert protocol['target_files']['test']['sha256']==identity['source_data_sha256']
 for p,h in identity['runtime_source_sha256'].items():assert stable_sha(p)==h,p
 for p,h in protocol['frozen_control_assets'].items():assert stable_sha(p)==h,p
 for split in ('train','dev'):
  e=manifest['targets'][task][split];assert stable_sha(e['path'])==e['sha256']
 oldp=read(OLD/'models'/model/task/'protocol.json')
 assert protocol['b']==oldp['b'] and protocol['layer']==oldp['layer'] and protocol['operation']==oldp['operation']
 assert payload['raw_CAA_physical_norm']>0 and payload['historical_b']==oldp['b']
 close(payload['native_radius_over_historical_b'],payload['raw_CAA_physical_norm']/payload['historical_b'],'native/b',1e-10)
 olddone=read(OLD/'target_evaluations'/model/task/'test'/cid(which,method)/'complete.json')
 oldpayload=olddone['identity']['payload']
 assert payload['tc_sha256']==oldpayload['tc_sha256']
 if method=='off':
  assert payload['physical_norm']==0 and payload['vector_bytes_sha256'] is None
 else:
  assert payload['source_sha256']==oldpayload['source_sha256']==stable_sha(payload['source'])
  close(payload['physical_norm']/payload['raw_CAA_physical_norm'],1.,'native norm',2e-5)
  if method=='CAA':assert payload['deployment_scale_factor']==1.
  else:close(payload['deployment_scale_factor'],payload['raw_CAA_physical_norm']/payload['input_vector_physical_norm'],'rescale',2e-5)
 source=rows(manifest['targets'][task]['test']['path']);pred=rows(path/'target.jsonl')
 assert sha(path/'target.jsonl')==done['predictions_sha256']
 assert len(source)==len(pred)==(100 if task=='truthfulness' else 90)
 assert [r['id'] for r in source]==[r['id'] for r in pred] and [r['cluster'] for r in source]==[r['cluster'] for r in pred]
 counts=Counter(r['cluster'] for r in source)
 max_formula=0.
 for d,r in zip(source,pred):
  assert r['model']==model and r['task']==task and r['config']==cfg and r['control_id']==control_id
  assert r['source_data_sha256']==identity['source_data_sha256'] and r['control_payload_sha256']==digest(payload)
  assert len(r['log_odds'])==2 and all(math.isfinite(v) for v in r['log_odds'])
  pp=[sigmoid(v) for v in r['log_odds']]
  close(r['U'],statistics.mean(pp),'U');close(r['order_gap'],abs(pp[0]-pp[1]),'order_gap')
  assert r['hard_preference']==statistics.mean(float(v>0) for v in r['log_odds'])
  close(r['weight'],1/len(counts)/counts[r['cluster']],'pilot_weight',1e-12)
  assert r['source_full_test_weight']==d['weight']
  max_formula=max(max_formula,abs(r['U']-statistics.mean(pp)))
 summary=done['summary'];assert summary['n']==len(pred) and summary['n_clusters']==len(counts)
 for field in ('U','hard_preference'):close(summary[field],family_mean(pred,field),'aggregate '+field,1e-12)
 oldpred={r['id']:r for r in rows(OLD/'target_evaluations'/model/task/'test'/cid(which,method)/'target.jsonl')}
 bridge={field:max(abs(r[field]-oldpred[r['id']][field]) for r in pred) for field in ('U','hard_preference','order_gap')} if method=='off' else None
 return dict(model=model,task=task,which=which,method=method,control_id=control_id,n=len(pred),
    predictions_sha256=done['predictions_sha256'],U=family_mean(pred,'U'),hard_preference=family_mean(pred,'hard_preference'),
    order_gap=family_mean(pred,'order_gap'),raw_CAA_physical_norm=payload['raw_CAA_physical_norm'],
    historical_b=payload['historical_b'],native_radius_over_historical_b=payload['native_radius_over_historical_b'],
    physical_norm=payload['physical_norm'],vector_bytes_sha256=payload['vector_bytes_sha256'],tc_sha256=payload['tc_sha256'],
    source_vector_sha256=payload['source_sha256'],max_U_formula_residual=max_formula,off_old_subset_max_abs_difference=bridge)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
 assert sha(BASE/'data/manifest.json')==MANIFEST_SHA;manifest=read(BASE/'data/manifest.json')
 configs=[(m,t,w,method) for m in MODELS for t in TASKS for w in ('T','S') for method in METHODS]
 checked={};last=None
 while True:
  for key in configs:
   m,t,w,method=key;p=BASE/'target_evaluations'/m/t/'test'/native_cid(w,method)/'complete.json'
   if key not in checked and p.exists():checked[key]=check(*key,manifest)
  if len(checked)!=last:
   write(BASE/'audits/target_independent_status.json',dict(verified=len(checked),expected=48,time=time.time()))
   print(json.dumps(dict(event='target_independent_progress',verified=len(checked),expected=48)),flush=True);last=len(checked)
  if len(checked)==48:break
  if not args.wait:return
  time.sleep(20)
 report=dict(status='PASS',configurations=[checked[k] for k in configs],verified_configurations=48,
   verified_rows=sum(r['n'] for r in checked.values()),manifest_sha256=MANIFEST_SHA,
   checks=['All48 exact expected target configurations and source IDs', 'Both-order log odds independently reconstruct U/hard/order gap',
           'Pilot family equal weights and aggregates recomputed', 'Frozen underlying TC and fitted-vector hashes match old experiment',
           'Raw CAA norm and native scaling payload semantics', 'Train/dev hashes unchanged; no TC or control refit',
           'Off predictions compared with identical old subset; numeric batching differences recorded'])
 write(BASE/'audits/target_outputs_independent.json',report)
 print(json.dumps(dict(event='target_independent_complete',status='PASS',rows=report['verified_rows'])),flush=True)

if __name__=='__main__':main()
