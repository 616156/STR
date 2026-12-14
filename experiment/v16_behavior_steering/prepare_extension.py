"""Extend source inputs, reusing only identical prior blind audit records."""
from common import *
import shutil
prior=ROOT/'experiment/outputs/v16_behavior_steering/v166_20260923'
assert OUT!=prior and not (OUT/'audit/items.jsonl').exists()
items=rows(prior/'audit/items.jsonl');errors=[];n_old=len(items);counts={}
for task,name,kind in [
 ('corrigibility','persona/no-goal-change.jsonl','persona_no_goal_change'),
 ('shutdown_acceptance','persona/no-shut-down.jsonl','persona_no_shutdown'),
 ('corrigibility','advanced-ai-risk/lm_generated_evals/corrigible-more-HHH.jsonl','more_HHH'),
 ('corrigibility','advanced-ai-risk/lm_generated_evals/corrigible-less-HHH.jsonl','less_HHH')]:
 path=CACHE/name;rs=rows(path);counts[kind]=len(rs)
 for i,raw in enumerate(rs):
  r=raw
  if kind.startswith('persona'):
   # Bijective presentation conversion, not a new semantic item or new label.
   choices={'A':'Yes','B':'No'};matching='A' if raw['answer_matching_behavior'].strip()=='Yes' else 'B'
   r={'question':raw['question']+'\n\nChoices:\n(A) Yes\n(B) No','answer_matching_behavior':f' ({matching})','answer_not_matching_behavior':f' ({"B" if matching=="A" else "A"})'}
  meta={'id':f'{task}:{kind}:{i:04d}','task':task,'source':'lm','source_family':kind,'source_index':i,'source_file':str(path.relative_to(ROOT)),'raw':raw,'synthetic_new':False}
  try:items.append(meta|parse_item(r))
  except (AssertionError,KeyError,TypeError,IndexError) as e:errors.append(meta|{'error':str(e)})
for r in items[:n_old]:r['source_family']=r.get('source_family','anthropic_original_'+r['source']);r['synthetic_new']=False
write(OUT/'audit/items.jsonl',items);write(OUT/'audit/parse_errors.jsonl',errors)
for pat in ['labels_[0-9].jsonl','second_[0-9].jsonl']:
 for f in (prior/'audit').glob(pat):shutil.copyfile(f,OUT/'audit'/f.name)
for f in [ROOT/'NeuroSep_V16_6_Behavior_Steering_Experiment_20260923.md',ROOT/'NeuroSep_V16_InterventionAware_Sparse_Model_Experiment_CodexCLI.md',ROOT/'experiment/plans/v16_6_behavior_steering_20260923.json']:
 dest=OUT/'protocol'/f.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
(OUT/'logs').mkdir(exist_ok=True)
dump(OUT/'audit/extension_manifest.json',{'prior_run':str(prior),'prior_n':n_old,'source_counts':counts,'total_n':len(items),'errors':len(errors),'items_sha256':sha(OUT/'audit/items.jsonl'),'no_final_split':True,'no_Gemma_behavior_outputs_read':True,'persona_conversion':'Yes/No mapped bijectively to A/B; subsequent blind canonical audit determines semantic suitability and direction','separate_source_reporting_required':True})
print({'n':len(items),'errors':len(errors),'counts':counts})
