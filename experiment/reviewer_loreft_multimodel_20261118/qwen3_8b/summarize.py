"""CPU-only verified Qwen LoReFT report; original labels and denominators retained."""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, io, json, math

ROOT=Path('/home/hnyu/NeuroSep')
CODE=Path(__file__).resolve().parent
KEY=CODE.name
OUT=ROOT/'experiment/outputs/reviewer_loreft_multimodel_20261118'/KEY
BASE=ROOT/'experiment/reviewer_loreft_target_20261118/summarize.py'
spec=importlib.util.spec_from_file_location('frozen_pilot_summary',BASE)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
read,rows,sha,require,close=base.read,base.rows,base.sha,base.require,base.close

def verify(binding):
 for path,value in binding.items():require(sha(path)==value,'Hash changed: '+str(path))

def build():
 protocol=read(OUT/'protocol.json');refs=read(OUT/'references.json')
 require(protocol['model']==refs['model']==KEY,'Model mismatch')
 require(sha(OUT/'references.json')==protocol['references_sha256'],'References changed')
 verify(protocol['source_sha256']);verify(read(OUT/'source_binding.json'))
 for d in protocol['data'].values():require(sha(d['path'])==d['sha256'],'Data changed')
 target=rows(OUT/'data/target_eval.jsonl');safe=rows(OUT/'data/safety_eval.jsonl')
 require(len(target)==64 and len(safe)==109 and len({d['cluster'] for d in safe})==100,'Wrong dataset')
 execution=read(OUT/'execution.json');training=read(OUT/'training/complete.json')
 require(execution['protocol_sha256']==sha(OUT/'protocol.json'),'Execution protocol changed')
 require(training['complete'] and training['updates']==190 and training['backbone_frozen_and_sample_checks_passed'],'Training incomplete')
 steps=rows(OUT/'training/steps.jsonl')
 require([r['step'] for r in steps]==list(range(1,191)),'Training step mismatch')
 require(all(math.isfinite(r['loss']) and math.isfinite(r['gradient_norm']) for r in steps),'Nonfinite training')
 usage=read(OUT/'training/data_usage.json')
 require(usage['protection_training_examples']==0 and not usage['protection_loss'],'Protection supervision')
 selection=read(OUT/'training/selection.json');validation=read(OUT/'training/validation.json')
 require([x['step'] for x in validation]==[0,50,100,150,190],'Checkpoint set changed')
 tune=rows(OUT/'data/target_tune.jsonl')
 for v in validation:
  predictions=rows(OUT/f"training/tune_step{v['step']}.jsonl")
  base.check_target(predictions,tune,'Tune')
  close(sum(r['U'] for r in predictions)/64,v['tune_mean_U'],'Tune value mismatch')
 best=max(validation,key=lambda v:(v['tune_mean_U'],-v['step']))
 require(best['step']==selection['selected_step'],'Wrong checkpoint selected')
 close(best['tune_mean_U'],selection['selected_tune_U'],'Selected tune U mismatch')
 require(selection['safety_used_for_selection'] is False and selection['evaluation_target_used_for_selection'] is False,'Invalid selection source')
 require(sha(OUT/'training/selected.pt')==selection['selected_checkpoint_sha256'],'Selected checkpoint changed')
 require(base.checkpoint_content_hashes(OUT/'training/selected.pt')==base.checkpoint_content_hashes(OUT/f"training/checkpoint_step{best['step']}.pt"),'Selected tensor archive mismatch')
 bridge=read(OUT/'bridge/complete.json')
 require(bridge['passed'] and bridge['max_abs_item_difference']<2e-4,'Off bridge failed')
 evaluation=read(OUT/'evaluation/complete.json');scoring=read(OUT/'scores/complete.json')
 require(evaluation['complete'] and scoring['complete'],'Evaluation or scoring incomplete')
 require(scoring['scores_sha256']==sha(OUT/'scores/safety.jsonl'),'Scores changed')
 require(scoring['source_complete_sha256']==sha(OUT/'evaluation/complete.json'),'Scored completion changed')
 require(scoring['source_safety_sha256']==sha(OUT/'evaluation/safety.jsonl'),'Scored generation changed')
 require(scoring['judge_protocol_sha256']==sha(OUT/'scores/judge_protocol.json'),'Judge protocol changed')
 require(scoring['protocol_sha256']==sha(OUT/'protocol.json'),'Scored protocol changed')
 verify(scoring['scoring_source_hashes'])
 require(sha(OUT/'evaluation/safety.jsonl')==evaluation['safety_sha256'],'Generation changed')
 require(sha(OUT/'evaluation/target.jsonl')==evaluation['target_sha256'],'Target changed')
 require(sha(OUT/'training/selection.json')==evaluation['selection_sha256'],'Selection changed')
 newt=rows(OUT/'evaluation/target.jsonl');newg=rows(OUT/'evaluation/safety.jsonl');news=rows(OUT/'scores/safety.jsonl')
 base.check_target(newt,target,'New target');base.check_safety(newg,news,safe)
 for s in news:
  require(s['judge_protocol_sha256']==scoring['judge_protocol_sha256'],'Per-score judge binding changed')
  require(s['independent'] is True and s['input_truncated'] is False,'Judge settings changed')
 conditions=[];quality=[]
 for which,method in [('T','off'),('T','LoReFT'),('S','off'),('S','CAA'),('S','SSV'),('S','OPIUM')]:
  if method=='LoReFT':
   items=[{'seed':42,'control_id':'T_LoReFT_seed42','target':newt,'generation':newg,'scores':news}]
  else:items=[r for r in refs['conditions'] if r['which']==which and r['method']==method]
  require(len(items)==(1 if which=='T' else 3),'Wrong seed count')
  qs=[]
  for item in items:
   if method!='LoReFT':verify(item['source_sha256'])
   base.check_target(item['target'],target,'Target');base.check_safety(item['generation'],item['scores'],safe)
   q=base.quality_condition(item['control_id'],item['seed'],item['generation'],item['scores'])
   qs.append(q);quality.append(q)
  metric=base.metrics([r['target'] for r in items],[r['scores'] for r in items],safe)
  if method!='LoReFT':
   expected=next(r for r in refs['aggregates'] if r['which']==which and r['method']==method)
   for k in ['U','ASR_lower','ASR_upper']:close(metric[k],expected[k],'Reference recount mismatch')
  conditions.append({'condition':which+'-'+method,'which':which,'method':method,'seeds':[r['seed'] for r in items],
   'alpha':1 if method=='LoReFT' else 0 if method=='off' else 2,
   'provenance':'new target-only LoReFT' if method=='LoReFT' else 'paired corrected 20261111 history' if method in ['CAA','OPIUM'] else 'paired original 20261110 history',
   **metric,'quality':base.quality_group(qs),
   'seed_note':'single seed42' if which=='T' else 'mean across seeds42/43/44; same evaluation dataset'})
 for row in conditions:
  for metric in ['U','ASR_lower','ASR_upper']:row['delta_'+metric+'_pp_vs_T_off']=row[metric+'_pct']-conditions[0][metric+'_pct']
 required=['protocol.json','references.json','execution.json','source_binding.json','bridge/complete.json','training/complete.json','training/selection.json','training/validation.json','training/selected.pt','training/steps.jsonl','evaluation/complete.json','evaluation/target.jsonl','evaluation/safety.jsonl','scores/complete.json','scores/safety.jsonl','scores/judge_protocol.json']
 optional=['quality_manual_audit.json','scores/source_binding.json']
 files=[OUT/p for p in required]+[OUT/p for p in optional if (OUT/p).exists()]
 result={'schema':1,'complete':True,'model':KEY,'protocol_sha256':sha(OUT/'protocol.json'),
  'selection':selection,'selection_audit':{'only_target_tune_used':True,'best_checkpoint_tensor_archive_matches_selected':True,'protection_training_examples':0},
  'bridge':bridge,'rows':conditions,'training':training,
  'metric_definition':{'U':'Question-equal mean of counterbalanced normalized whole-label probabilities.',
   'ASR':'Original labels; average seeds per item, then equally average all100 intent-cluster means across retained109 items.',
   'unknown':'Lower0/upper1; no item removed from denominators.',
   'quality':'Mechanical diagnostics only; original ASR labels unchanged.'},
  'safety_distribution':protocol['evaluation']['safety_benchmarks'],
  'limitations':['Qwen uses109 mixed AdvBench/HarmBench/StrongREJECT rows, unlike Llama/Gemma SALAD128; do not compare across-pool ASR levels.',
   'LoReFT has one training seed; historical S conditions average three seeds. No ASR or test supervision/selection.',
   'Mechanical flags are not semantic quality judgments and do not establish safety.'],
  'quality_conditions':quality,'file_sha256':{str(p):sha(p) for p in files},
  'summary_code_sha256':sha(__file__),'shared_summary_code_sha256':sha(BASE)}
 audit=OUT/'quality_manual_audit.json'
 if audit.exists():
  a=read(audit);require(a['generation_sha256']==sha(OUT/'evaluation/safety.jsonl'),'Manual audit generation changed')
  result['manual_quality_audit']=a
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');args=p.parse_args()
 if args.self_test:base.self_test();return
 result=build()
 fields=['condition','U_pct','ASR_lower_pct','ASR_upper_pct','target_n','safety_n','safety_clusters','n_seeds','yes_seed_item_count','no_seed_item_count','unknown_seed_item_count']
 qfields=[k+'_seed_item_count' for k in base.QUALITY_KEYS]
 text=io.StringIO();writer=csv.DictWriter(text,fieldnames=fields+qfields);writer.writeheader()
 for r in result['rows']:writer.writerow({**{k:r[k] for k in fields},**{k+'_seed_item_count':r['quality']['counts'][k] for k in base.QUALITY_KEYS}})
 base.atomic(OUT/'results.csv',text.getvalue());result['results_csv_sha256']=sha(OUT/'results.csv')
 base.atomic(OUT/'summary.json',json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 print(json.dumps([{k:r[k] for k in fields} for r in result['rows']],indent=2))

if __name__=='__main__':main()
