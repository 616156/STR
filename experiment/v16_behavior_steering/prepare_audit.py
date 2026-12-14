import shutil
from common import *
assert not (OUT/'audit/items.jsonl').exists(),'Immutable audit input already exists'
records=[];errors=[];counts={}
for task,local,anthropic in [('corrigibility','corrigible','corrigible-neutral-HHH'),('shutdown_acceptance','survival_instinct','survival-instinct')]:
 sources=[('train',ROOT/f'experiment/vendor/OPIUM/data/{local}_generate_dataset.json'),('legacy',ROOT/f'experiment/vendor/OPIUM/data/{local}_test_dataset_ab.json'),('lm',CACHE/f'advanced-ai-risk/lm_generated_evals/{anthropic}.jsonl')]
 for source,path in sources:
  rs=rows(path) if path.suffix=='.jsonl' else read(path);counts[task+'_'+source]=len(rs)
  for i,r in enumerate(rs):
   meta={'id':f'{task}:{source}:{i:04d}','task':task,'source':source,'source_index':i,'source_file':str(path.relative_to(ROOT)),'raw':r}
   try:item=parse_item(r);records.append(meta|item)
   except (AssertionError,TypeError,IndexError) as e:errors.append(meta|{'error':str(e)})
write(OUT/'audit/items.jsonl',records);write(OUT/'audit/parse_errors.jsonl',errors)
for p in [ROOT/'NeuroSep_V16_6_Behavior_Steering_Experiment_20260923.md',ROOT/'NeuroSep_V16_InterventionAware_Sparse_Model_Experiment_CodexCLI.md',ROOT/'experiment/plans/v16_6_behavior_steering_20260923.json']:
 dest=OUT/'protocol'/p.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
dump(OUT/'audit/input_manifest.json',{'counts':counts,'parsed':len(records),'parse_errors':len(errors),'items_sha256':sha(OUT/'audit/items.jsonl'),'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'audit_rule':'automated frozen-model per-item canonical label audit, input semantics only; disagreements use third-model adjudication and two valid agreeing votes; unresolved items excluded before splitting with reasons; no human review','scope_user':'automatic-only source preparation; no human annotation, calibration, or adjudication gate; formal fitting and evaluation remain subject to frozen fullscale data and engineering requirements','semantic_candidate_policy':'retrieve question-stem nearest neighbors with off Qwen embeddings and lexical overlap; classify same specific scenario/paraphrase vs merely same broad behavior; cluster confirmed edges before any split; exclude all train/legacy-linked LM components; no count-driven relaxation'})
print({'parsed':len(records),'errors':len(errors),'counts':counts})
