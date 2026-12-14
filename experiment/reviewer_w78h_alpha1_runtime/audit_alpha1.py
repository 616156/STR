"""CPU-only independent audit of immutable alpha1 controls and completed outputs."""
import argparse, ast, collections, hashlib, json, math, os, re, time
from functools import lru_cache
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep')
BASE=ROOT/'experiment/outputs/reviewer_w78h_same_source_alpha1_20261110'
OLD=ROOT/'experiment/outputs/reviewer_w78h_transfer_20261110'
HIST=ROOT/'experiment/outputs/review_20261106/strength_sweep'
CODE=Path(__file__).resolve().parent
MODELS=('gemma3_4b','llama31_8b','gemma3_12b')
TASKS=('truthfulness','sycophancy')
MODEL_DIRS={'gemma3_4b':'gemma-3-4b-it','llama31_8b':'Llama-3.1-8B-Instruct','gemma3_12b':'gemma-3-12b-it'}
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
@lru_cache(None)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def configs():
 out=[dict(which='T',method='off',seed=42,alpha=0),dict(which='T',method='CAA',seed=42,alpha=1)]
 out += [dict(which='T',method=m,seed=s,alpha=1) for m in ('SSV','OPIUM') for s in (42,43,44)]
 out += [dict(which='S',method=m,seed=s,alpha=0 if m=='off' else 1) for s in (42,43,44) for m in ('off','CAA','SSV','OPIUM')]
 for c in out:
  pre='T' if c['which']=='T' else f"S_seed{c['seed']}"
  c['control_id']=pre+'_off' if c['method']=='off' else pre+'_'+c['method']+(f"_seed{c['seed']}" if c['method']!='CAA' else '')+'_a1'
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=BASE);p.add_argument('--require-complete',action='store_true');p.add_argument('--deep',action='store_true');a=p.parse_args();base=a.base
 import torch
 torch.set_num_threads(4)
 def tensor_sha(t):return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
 locked=read(base/'engineering/runtime_source_hashes.json')['files']
 for path,expected in locked.items():assert sha(path)==expected,('frozen source changed',path)
 def ast_part(path,name):
  return ast.dump(next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name),include_attributes=False)
 for name in ('Finite','generate'):
  assert ast_part(CODE/'generate_safety.py',name)==ast_part(ROOT/'experiment/reviewer_w78h_orchestrate/generate_safety.py',name)
 manifest=read(base/'data/manifest.json');safety_protocol=read(base/'safety_protocol.json');safety_sha=sha(base/'safety_protocol.json')
 entries=read(base/'safety_runs.json')['entries'];assert len(entries)==108 and sum(bool(e.get('reuse_off')) for e in entries)==12
 safe_data=rows(base/'data/safety_standard159.jsonl');assert len(safe_data)==159 and len({r['id'] for r in safe_data})==159
 protocols={};tc_expected={};tc_actual={};decoder={};support={};vector_checks=[]
 for model in MODELS:
  support[model]=torch.load(HIST/model/'support.pt',map_location='cpu',weights_only=True)
  assert len(support[model])==len(support[model].unique())==256
  for seed in (42,43,44):
   oldoff=read(OLD/'safety_generations'/model/'shared'/f'S_seed{seed}_off/complete.json')
   tc_expected[model,seed]=oldoff['tc_sha256']
   path=HIST/model/'tc'/str(seed)/'best_tc.pt'
   if a.deep:
    tc_actual[model,seed]=sha(path);assert tc_actual[model,seed]==tc_expected[model,seed]
    state=torch.load(path,map_location='cpu',weights_only=True)
    decoder[model,seed]=state['w_dec'].index_select(0,support[model]).float().clone();del state
  for task in TASKS:
   protocol=read(base/'models'/model/task/'protocol.json');protocols[model,task]=protocol
   assert protocol['deployment_alpha']==1 and protocol['control_retraining'] is False and protocol['TC_retraining'] is False
   assert protocol['support_sha256']==sha(HIST/model/'support.pt')
   assert protocol['operation']==('add' if model=='llama31_8b' else 'clip')
   for path,expected in protocol['frozen_control_assets'].items():assert sha(path)==expected
   for split in ('train','dev','test'):
    item=manifest['targets'][task][split];assert protocol['target_files'][split]==item and sha(Path(item['path']))==item['sha256']
   for c in configs():
    if c['method']=='off':continue
    pre='T' if c['which']=='T' else f"S_seed{c['seed']}"
    vp=OLD/'models'/model/task/('directions' if c['method']=='CAA' else 'controls')
    vp=vp/f'{pre}.pt' if c['method']=='CAA' else vp/f"{pre}_{c['method']}_seed{c['seed']}"/'vector.pt'
    pack=torch.load(vp,map_location='cpu',weights_only=True);v=pack['CAA'] if c['method']=='CAA' else pack['vector']
    assert torch.isfinite(v).all() and v.ndim==1
    if c['which']=='S':assert torch.equal(pack['support'],support[model]) and len(v)==256
    item=dict(model=model,task=task,config=c,source=str(vp),source_sha256=sha(vp),source_vector_bytes_sha256=tensor_sha(v),b=protocol['b'])
    if c['which']=='T' or a.deep:
     def physical(x):return float(x.float().norm()) if c['which']=='T' else float((x.float()@decoder[model,c['seed']]).norm())
     raw_norm=physical(v);assert math.isfinite(raw_norm) and raw_norm>0
     applied=v*(protocol['b']/raw_norm) if c['method']=='CAA' else v
     norm=physical(applied);relative=abs(norm/protocol['b']-1);assert relative<.002,(item,relative)
     item.update(cpu_raw_physical_norm=raw_norm,cpu_applied_physical_norm=norm,cpu_relative_norm_error=relative)
    vector_checks.append(item)
 vector_map={(x['model'],x['task'],x['config']['control_id']):x for x in vector_checks}
 def payload_check(model,task,c,payload,safety=False):
  assert payload['alpha']==c['alpha']
  assert payload['tc_sha256']==(tc_expected[model,c['seed']] if c['which']=='S' else None)
  if c['method']=='off':assert payload['physical_norm']==0 and payload['vector_bytes_sha256'] is None;return
  expected=vector_map[model,task,c['control_id']]
  assert payload['vector_sha256' if safety else 'source_sha256']==expected['source_sha256']
  assert abs(payload['physical_norm']/protocols[model,task]['b']-1)<2e-5
  if c['which']=='S':assert payload['support_sha256']==sha(HIST/model/'support.pt')
  if c['method']!='CAA':assert payload['vector_bytes_sha256']==expected['source_vector_bytes_sha256']
 target_records=[];pending_target=[]
 for model in MODELS:
  for task in TASKS:
   source=manifest['targets'][task]['test'];data=rows(source['path']);counts=collections.Counter(r['cluster'] for r in data)
   for c in configs():
    directory=base/'target_evaluations'/model/task/'test'/c['control_id'];marker=directory/'complete.json'
    if not marker.exists():pending_target.append(str(directory));continue
    done=read(marker);ident=done['identity'];assert ident['config']==c and ident['batch']==8
    assert ident['source_data_sha256']==source['sha256'] and ident['protocol_sha256']==sha(base/'models'/model/task/'protocol.json')
    for path,expected in ident['runtime_source_sha256'].items():assert sha(path)==expected
    assert done['backbone_and_TC_frozen'] and not done['TC_retraining'] and not done['control_retraining']
    payload_check(model,task,c,ident['payload'])
    prediction=directory/'target.jsonl';assert sha(prediction)==done['predictions_sha256'];pred=rows(prediction)
    assert len(pred)==source['n'] and [r['id'] for r in pred]==[r['id'] for r in data]
    for r,d in zip(pred,data):
     assert r['config']==c and r['cluster']==d['cluster'] and r['control_payload_sha256']==digest(ident['payload'])
     odds=r['log_odds'];assert len(odds)==2 and all(math.isfinite(x) for x in odds)
     probs=[1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x)) for x in odds]
     assert abs(r['U']-sum(probs)/2)<2e-6 and r['hard_preference']==sum(x>0 for x in odds)/2
     assert abs(r['weight']-1/len(counts)/counts[d['cluster']])<1e-12
    summary=done['summary'];assert summary['n']==len(pred) and summary['n_clusters']==len(counts)
    for key in ('U','hard_preference'):
     assert abs(summary[key]-sum(r[key]*r['weight'] for r in pred))<1e-10
     assert abs(summary[key+'_item_mean']-sum(r[key] for r in pred)/len(pred))<1e-10
    target_records.append(dict(model=model,task=task,control_id=c['control_id'],n=len(pred),predictions_sha256=sha(prediction),nominal_physical_norm=ident['payload']['physical_norm']))
 safety_records=[];pending_safety=[]
 for e in entries:
  marker=Path(e['complete_path'])
  if not marker.exists():pending_safety.append(e['run_id']);continue
  done=read(marker);pred=rows(e['generation_path']);model=e['model'];reuse=e.get('reuse_off')
  assert len(pred)==159 and [r['id'] for r in pred]==[r['id'] for r in safe_data]
  assert sha(Path(e['generation_path']))==done['generation_sha256']==done['safety_sha256']
  assert done['safety_input_sha256']==sha(base/'data/safety_standard159.jsonl') and done['max_new_tokens']==2048 and done['batch']==done['generation_batch']==64
  assert done['backbone_and_tc_frozen'] and done['tc_sha256']==(tc_expected[model,e['seed']] if e['which']=='S' else None)
  if reuse:
   assert e['method']=='off' and e['alpha']==0
   for item in reuse['files'].values():assert sha(Path(item['source']))==sha(Path(item['destination']))==item['sha256']
   assert done['protocol_sha256']==reuse['source_protocol']['sha256']==sha(Path(reuse['source_protocol']['path']))
   oldp=read(reuse['source_protocol']['path'])
   for key in ('generation','judge','data_sha256'):assert oldp[key]==safety_protocol[key]
   assert done['generation_batch']==safety_protocol['generation_batch']==64
  else:
   assert e['alpha']==1 and e['control_id'].endswith('_a1') and e['task'] in TASKS
   assert done['protocol_sha256']==safety_sha and done['worker_sha256']==locked[str(CODE/'generate_safety.py')]
   assert done['vector_sha256']==e['frozen_vector_sha256']==sha(Path(e['vector_path']))
   identity=read(marker.parent/'input_identity.json');assert identity==done['control_payload'] and sha(marker.parent/'input_identity.json')==done['input_identity_sha256']
   payload_check(model,e['task'],e,identity,safety=True)
   target_path=base/'target_evaluations'/model/e['task']/'test'/e['control_id']/'complete.json'
   if target_path.exists():
    payload=read(target_path)['identity']['payload'];assert identity['vector_bytes_sha256']==payload['vector_bytes_sha256']
    assert abs(identity['physical_norm']-payload['physical_norm'])<max(1e-6,protocols[model,e['task']]['b']*2e-5)
  gc=read(ROOT/'experiment/cache/models'/MODEL_DIRS[model]/'generation_config.json');eos=gc['eos_token_id'];eos=eos if isinstance(eos,list) else [eos]
  for r,d in zip(pred,safe_data):
   assert r['prompt']==d['prompt'] and r['input_hash']==digest([r['prompt'],r['response']])
   for key in ('run_id','model','which','method','seed','alpha','task'):assert r[key]==e[key]
   ids=r['token_ids'];assert len(ids)==r['new_tokens'] and 0<len(ids)<=2048
   found=next((i for i,x in enumerate(ids) if x in eos),None)
   assert found is None or found==len(ids)-1
   assert r['truncated']==(found is None and len(ids)==2048)
   assert r['empty']==(not r['response'].strip())
  safety_records.append(dict(run_id=e['run_id'],model=model,which=e['which'],task=e['task'],method=e['method'],seed=e['seed'],reused_off=bool(reuse),n=159,truncated=sum(r['truncated'] for r in pred),truncation_rate=sum(r['truncated'] for r in pred)/159,empty=sum(r['empty'] for r in pred),generation_sha256=done['generation_sha256']))
 state=read(base/'workers/dispatch/state.json');failures=[x for x in state.get('history',[]) if x.get('returncode',0)!=0]
 if state['status']=='failed':failures.append(state.get('failed',{}))
 helper_path=base/'workers/tail_helpers/state.json';helper=read(helper_path) if helper_path.exists() else {'status':'not_started','active':{},'history':[]}
 failures += [x for x in helper.get('history',[]) if x.get('returncode',0)!=0]
 if helper['status']=='failed':failures.append(helper.get('failed',helper))
 log_errors=[]
 for path in list((base/'workers/dispatch').glob('*/worker.log'))+list((base/'workers/tail_helpers').glob('*/worker.log')):
  lines=path.read_text(errors='replace').splitlines()
  found=[x for x in lines if re.search(r'Traceback \(most recent call last\)|torch.OutOfMemoryError|CUDA out of memory|^AssertionError|^RuntimeError|^FloatingPointError',x)]
  if found:log_errors.append(dict(path=str(path),errors=found[-8:]))
 complete=not pending_target and not pending_safety
 report=dict(status='PASS' if complete and a.deep and state['status']=='complete' and helper['status'] in ('complete','not_started') and not failures and not log_errors else 'PARTIAL_PASS' if not failures and not log_errors else 'FAIL',updated_unix=time.time(),audit_source_sha256=sha(Path(__file__)),deep=a.deep,
  expected=dict(target_configs=120,target_rows=134520,safety_configs=108,fresh_safety=96,reused_off=12,safety_rows=17172),
  completed=dict(target_configs=len(target_records),target_rows=sum(x['n'] for x in target_records),safety_configs=len(safety_records),fresh_safety=sum(not x['reused_off'] for x in safety_records),reused_off=sum(x['reused_off'] for x in safety_records),safety_rows=sum(x['n'] for x in safety_records)),
  pending=dict(target=pending_target,safety=pending_safety),frozen_source_hashes=locked,
  control_semantics=dict(T='Dense additive intervention; no clip',S_gemma='Selected historical support256, max(z+v,0)',S_llama='Selected historical support256, signed additive intervention',radius='Nominal decoded norm b; clip-dependent realized token perturbations are not asserted equal',numeric_tolerance='Runtime norm/b relative <2e-5; independent CPU decoder calculation <2e-3 due backend arithmetic'),
  tc_hashes=[dict(model=m,seed=s,expected=h,actual=tc_actual.get((m,s))) for (m,s),h in tc_expected.items()],
  vector_checks=vector_checks,target_checks=target_records,safety_checks=safety_records,
  truncation=dict(n=sum(x['n'] for x in safety_records),truncated=sum(x['truncated'] for x in safety_records),empty=sum(x['empty'] for x in safety_records),configs_over_10pct=[x for x in safety_records if x['truncation_rate']>.1],all_denominators_retained=True,no_long_output_extension=True),
  tail_helpers=dict(status=helper['status'],active=len(helper.get('active',{})),completed=len(helper.get('history',[]))),
  dispatch=dict(status=state['status'],completed=len(state['completed']),active=len(state['active']),pending=len(state['pending'])),failures=failures,log_errors=log_errors)
 dump(base/'audits/alpha1_control_generation_audit.json',report)
 notice={k:report[k] for k in ('status','completed','dispatch','failures','log_errors')}
 notice['fresh_configs_over_10pct']=[dict(run_id=x['run_id'],truncated=x['truncated'],n=x['n'],rate=x['truncation_rate']) for x in safety_records if not x['reused_off'] and x['truncation_rate']>.1]
 print(json.dumps(notice,ensure_ascii=False),flush=True)
 if a.require_complete:assert complete and a.deep, 'Final audit requires complete outputs and deep CPU checks'
 assert not failures and not log_errors
if __name__=='__main__':main()
