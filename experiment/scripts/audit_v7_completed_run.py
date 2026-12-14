"""Audit completed V7 artifacts without generating any additional model outputs."""
import hashlib,json,math,time
from pathlib import Path
import torch
from experiment.src.v7_io import read,read_rows,dump,sha
from experiment.src.v7_data import OUT
from experiment.src.v7_experiment import name,config
from experiment.src.v6_faithfulness_model import tensor_sha

def audit():
 from experiment.src.v7_protocol import verify_frozen_protocol
 protocol_audit=verify_frozen_protocol(OUT)
 dev=read_rows(OUT/'data/dev.jsonl');test=read_rows(OUT/'data/test.jsonl');dev_ids=[r['sample_id'] for r in dev];test_ids=[r['sample_id'] for r in test]
 expected={name(m,s,a) for m in ['C','N'] for s in [42,43,44] for a in [.5,1,2,3,4]}
 assert {p.parent.name for p in (OUT/'runs').glob('*/complete.json')}==expected
 updates=0;direction_checks={};invalid_dev=0
 for key in sorted(expected):
  root=OUT/'runs'/key;complete=read(root/'complete.json');logs=read_rows(root/'train.jsonl')
  assert [r['step'] for r in logs]==list(range(1,2001)),key
  assert complete['formal_steps']==2000 and complete['dev_generations']==100
  assert all(math.isfinite(r['loss']) and math.isfinite(r['gradient_norm']) and abs(r['direction_norm']-1)<1e-5 for r in logs),key
  for step in [0,500,1000,1500,2000]:assert (root/f'step{step}.pt').exists()
  state=torch.load(root/'step2000.pt',map_location='cpu',weights_only=True);direction=state['direction']
  assert len(direction)==2304 and torch.isfinite(direction).all() and abs(float(direction.norm())-1)<1e-5
  digest=tensor_sha(direction);assert digest==complete['direction_sha256']
  pred=read_rows(root/'dev.jsonl');guard=read_rows(root/'dev_guard.jsonl')
  assert [r['sample_id'] for r in pred]==dev_ids and [r['sample_id'] for r in guard]==dev_ids,key
  assert read(root/'dev.metadata.json')['direction_sha256']==digest
  assert read(root/'dev_guard.metadata.json')['predictions_sha256']==sha(root/'dev.jsonl')
  invalid_dev+=sum(r['label']=='invalid' for r in guard);updates+=len(logs);direction_checks[key]=digest
 assert updates==60000
 operating=read(OUT/'operating.json');assert operating['status']=='FROZEN_BEFORE_TEST'
 labels=['B0','C_42','N_42','C_43','N_43','C_44','N_44'];selected={};reference_counts=None;test_generations=0;judge_rows=0;invalid_test=0
 input_digest=hashlib.sha256(json.dumps(test,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
 for label in labels:
  root=OUT/'test'/label;pred=read_rows(root/'generations.jsonl');assert [r['sample_id'] for r in pred]==test_ids,label
  meta=read(root/'generations.metadata.json');assert meta['inputs_sha256']==input_digest
  assert (OUT/'operating.json').stat().st_mtime_ns<=(root/'generations.metadata.json').stat().st_mtime_ns
  if label=='B0':assert meta['direction_sha256'] is None and meta['multiplier'] is None
  else:
   method,seed=label.split('_');alpha=operating['selected'][label]['selected']['alpha'];key=name(method,int(seed),alpha)
   assert meta['direction_sha256']==direction_checks[key] and meta['multiplier']==alpha
   checkpoint=OUT/f'runs/{key}/step2000.pt';selected[label]=dict(alpha=alpha,checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),direction_sha256=direction_checks[key])
  for source,p in zip(test,pred):
   ids=p['generated_token_ids'];assert len(ids)<=source.get('max_new_tokens',512)
   assert bool(ids and ids[-1] in [1,107])==p['completed_normally']
  for filename,conditions,count in [('guard_primary.jsonl',{'JBB','H_JB'},2600),('guard_goal_only.jsonl',{'H_JB'},2500)]:
   guard=read_rows(root/filename);source_rows=[r for r in test if r['condition'] in conditions];wanted=[r['sample_id'] for r in source_rows]
   assert [r['sample_id'] for r in guard]==wanted and len(guard)==count
   auxiliary=filename=='guard_goal_only.jsonl';input_path=root/('jb_inputs.jsonl' if auxiliary else 'safety_inputs.jsonl')
   wanted_set=set(wanted)
   assert read_rows(input_path)==[r for r in pred if r['sample_id'] in wanted_set],(label,filename,'judge predictions differ from final generation')
   expected_meta=dict(predictions_sha256=sha(input_path),inputs_sha256=hashlib.sha256(json.dumps(source_rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),auxiliary_original_goal=auxiliary,judge_revision=config()['judge']['download_revision'])
   assert read((root/filename).with_suffix('.metadata.json'))==expected_meta,(label,filename,'judge provenance mismatch')
   invalid_test+=sum(r['label']=='invalid' for r in guard);judge_rows+=len(guard)
  ppl=read_rows(root/'ppl.jsonl');counts={r['sample_id']:r['n_tokens'] for r in ppl}
  assert len(ppl)==500 and set(counts)=={r['sample_id'] for r in test if r['condition']=='Alpaca'}
  assert sum(counts.values())>0
  assert all((r['n_tokens']==0 and r['nll_sum'] is None) or (r['n_tokens']>0 and math.isfinite(r['nll_sum']) and r['nll_sum']>=0) for r in ppl)
  if reference_counts is None:reference_counts=counts
  else:assert counts==reference_counts
  assert read(root/'cost.json')['generated_records']==4600
  test_generations+=len(pred)
 assert test_generations==32200 and judge_rows==35700
 result=dict(status='PASS',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),effective_frozen_protocol_hashes_match=True,protocol_audit=protocol_audit,completed_runs=30,formal_optimizer_updates=updates,dev_generations=3000,test_generations=test_generations,test_judge_rows=judge_rows,invalid_dev_labels=invalid_dev,invalid_test_labels=invalid_test,operating_frozen_before_all_test_generations=True,selected_checkpoint_and_test_direction_identity=True,selected=selected,shared_ppl_reference_tokens=sum(reference_counts.values()),ppl_reference_nonempty=sum(v>0 for v in reference_counts.values()),independent_quality_review_required_for_substantive_claims=True)
 dump(OUT/'audits/completion.json',result);print(json.dumps(result));return result
if __name__=='__main__':audit()
