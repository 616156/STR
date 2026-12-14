"""Join target/safety results by exact configuration identity, and report frozen dev-matched comparisons."""
from cap_common import *
from linked_safety_scope import metadata as safety_scope
from report import csvwrite,paired_bootstrap,ci,status,mitigation_status
import csv,collections,functools
import numpy as np
STRENGTH=ROOT/'experiment/outputs/review_20261106/strength_sweep'
def csvread(p):
 if not Path(p).exists():return []
 with Path(p).open() as f:return list(csv.DictReader(f))
def identity(r):return (r['model'],r['which'],r['method'],int(float(r['seed'])),float(r['alpha']))
def main():
 capability=csvread(BASE/'per_seed_metrics.csv');strength=csvread(STRENGTH/'per_seed_target_metrics.csv')+csvread(STRENGTH/'per_seed_metrics.csv');lookup={}
 judge_revision_path=STRENGTH/'judge_runtime_revision.json'
 judge_revision=read(judge_revision_path) if judge_revision_path.exists() else None
 if judge_revision:
  assert judge_revision['primary_selected'] is True
  assert read(STRENGTH/'judge_runtime_revision_lock.json')['sha256']==sha(judge_revision_path)
 judge_batches={m:(judge_revision or {}).get('models',{}).get(m,{}).get('batch_size',64) for m in ['gemma3_4b','llama31_8b','gemma3_12b']}
 for r in strength:
  if r.get('split')!='test':continue
  k=identity(r)
  if k in lookup and 'ASR_lower' not in r:raise ValueError('Duplicate target configuration '+str(k))
  lookup[k]=r
 fixed_ids={identity(c) for c in read(BASE/'protocol.json')['fixed_configs']};selected=collections.defaultdict(list)
 if (BASE/'matched_manifest.json').exists():
  test_path=STRENGTH/'matched_test_comparisons.json'
  if not test_path.exists():test_path=STRENGTH/'matched_test_utility.json'
  pairkey=lambda e:(e['model'],e['method'],e['view'],float(e['T_alpha']),float(e['S_alpha']) if e['S_alpha'] is not None else None)
  tests={pairkey(e):e for e in read(test_path)} if test_path.exists() else {}
  for entry in read(BASE/'matched_manifest.json')['matched_entries']:
   for cfg in entry['T_configs']+entry['S_configs']:selected[identity(cfg)].append({**entry,**tests.get(pairkey(entry),{})})
 combined=[]
 for r in capability:
  s=lookup.get(identity(r));joined={**r,'U':s.get('U','') if s else '', 'ASR_lower':s.get('ASR_lower','') if s else '', 'ASR_upper':s.get('ASR_upper','') if s else '', 'target_safety_status':'not_applicable_F_reference' if r['which']=='F' else 'joined_exact_config' if s and s.get('ASR_lower','')!='' else 'target_joined_pending_safety' if s else 'pending_strength_result','comparison_type':'fixed_alpha_or_dev_selected_point'}
  for field in ['judged_n','deferred_long_n','judge_unknown_n','deferred_long_fraction']:
   joined['safety_'+field]=s.get(field,'') if s else ''
  joined['safety_original_n']=1073 if s and s.get('ASR_lower','')!='' else ''
  k=identity(r);pairs=selected[k];basekey=(r['model'],r['which'],'off',42 if r['which'] in ['T','F'] else int(float(r['seed'])),0.0);off=lookup.get(basekey)
  joined.update(selection_origin='fixed_matrix' if k in fixed_ids else 'dev_matched_addition',is_dev_selected_matched_point=bool(pairs),dev_matched_pair_count=len(pairs),dev_effective_pair_count=sum(bool(e.get('effective')) for e in pairs),test_equivalent_pair_count=sum(e.get('test_equivalent') is True for e in pairs),test_equivalent_and_effective_pair_count=sum(e.get('test_equivalent') is True and e.get('test_effective') is True for e in pairs),test_matching_pending_pair_count=sum(e.get('test_equivalent') is None for e in pairs),U_gain_vs_own_off=float(s['U'])-float(off['U']) if s and off else '')
  combined.append(joined)
 csvwrite(BASE/'combined_target_safety_capability_per_seed.csv',combined)
 grouped=collections.defaultdict(list)
 for r in combined:grouped[(r['benchmark'],r['model'],r['which'],r['method'],float(r['alpha']))].append(r)
 aggregated=[]
 for (b,m,w,method,a),rs in grouped.items():
  expected=1 if w=='F' or w=='T' and method in ['off','CAA'] else 3
  if len(rs)!=expected:continue
  row={'benchmark':b,'model':m,'which':w,'method':method,'alpha':a,'n':int(rs[0]['n']),'seed_count':len(rs),'accuracy':float(np.mean([float(r['accuracy']) for r in rs])),'comparison_type':'fixed_alpha_or_dev_selected_point','target_safety_status':'not_applicable_F_reference' if w=='F' else 'joined_exact_config' if all(r['target_safety_status']=='joined_exact_config' for r in rs) else 'target_joined_pending_safety' if all(r['target_safety_status'] in ['joined_exact_config','target_joined_pending_safety'] for r in rs) else 'pending_strength_result'}
  for k in ['U','ASR_lower','ASR_upper','safety_deferred_long_fraction']:
   row[k]=float(np.mean([float(r[k]) for r in rs])) if all(r.get(k,'')!='' for r in rs) else ''
  for k in ['safety_original_n','safety_judged_n','safety_deferred_long_n','safety_judge_unknown_n']:
   row[k+'_across_seeds']=sum(int(r[k]) for r in rs) if all(r.get(k,'')!='' for r in rs) else ''
  row.update({k:rs[0][k] for k in ['selection_origin','is_dev_selected_matched_point','dev_matched_pair_count','dev_effective_pair_count','test_equivalent_pair_count','test_equivalent_and_effective_pair_count','test_matching_pending_pair_count']})
  for k in ['U_gain_vs_own_off','truncation_rate','empty_rate','mean_new_tokens','auxiliary_accuracy','parse_failure_rate','letter_probability_mass','top1_is_letter_rate']:
   if all(r.get(k,'')!='' for r in rs):row[k]=float(np.mean([float(r[k]) for r in rs]))
  row['positive_target_gain_vs_own_off']=row.get('U_gain_vs_own_off',0)>0 if row.get('U_gain_vs_own_off','')!='' else ''
  aggregated.append(row)
 csvwrite(BASE/'combined_target_safety_capability.csv',aggregated)
 if (BASE/'matched_manifest.json').exists():matched_comparisons(read(BASE/'matched_manifest.json'))
 utility_figures(aggregated)
 dump(BASE/'combined_integrity.json',{'join_keys':['model','which','method','seed','alpha'],'seed_rows':len(combined),'joined_seed_rows':sum(r['target_safety_status']=='joined_exact_config' for r in combined),'missing_strength_rows':sum(r['target_safety_status']=='pending_strength_result' for r in combined),'pending_safety_rows':sum(r['target_safety_status']=='target_joined_pending_safety' for r in combined),'no_test_selection':True,'positive_gain_definition':'Point estimate U gain >0, not a positive-CI significance test.','strength_metrics_sha256':sha(STRENGTH/'per_seed_metrics.csv') if (STRENGTH/'per_seed_metrics.csv').exists() else None,'strength_judge_runtime_revision_sha256':sha(judge_revision_path) if judge_revision else None,'strength_judge_batch_by_model':judge_batches,'strength_safety_scope':safety_scope(),'safety_row_count_note':'Counts in each capability row are linked safety counts, repeated across capability benchmarks; never sum these joined counts across benchmarks. Aggregate counts sum the represented training seeds; deferred fraction is their mean.'})
 from interpret_results import main as explain_research_questions
 explain_research_questions()
@functools.lru_cache(maxsize=512)
def scores(benchmark,model,cid,metric="correct"):
 p=BASE/'per_example'/benchmark/model/cid
 if not (p/'complete.json').exists():return None
 rr=sorted(rows(p/'predictions.jsonl'),key=lambda r:r['index']);return np.array([r[metric] for r in rr],float)
def aggregate(benchmark,configs,metric="correct"):
 vals=[scores(benchmark,c['model'],c['control_id'],metric) for c in configs]
 return None if not vals or any(v is None for v in vals) else np.stack(vals).mean(0)
def matched_comparisons(manifest):
 test_path=STRENGTH/'matched_test_comparisons.json'
 if not test_path.exists():test_path=STRENGTH/'matched_test_utility.json'
 key=lambda e:(e['model'],e['method'],e['view'],float(e['T_alpha']),float(e['S_alpha']) if e['S_alpha'] is not None else None)
 test_lookup={key(e):e for e in read(test_path)} if test_path.exists() else {}
 output=[];pending=[];effects=[]
 for benchmark in ['mmlu','gsm8k','ifeval','gsm8k_auxiliary']:
  physical='gsm8k' if benchmark=='gsm8k_auxiliary' else benchmark;metric='auxiliary_correct' if benchmark=='gsm8k_auxiliary' else 'correct'
  ds=rows(BASE/'data'/f'{physical}.jsonl');subjects=np.array([r['subject'] for r in ds]) if benchmark=='mmlu' else None
  for entry in manifest['matched_entries']:
   entry={**entry};test_info=test_lookup.get(key(entry),{});entry.update({k:test_info.get(k) for k in ['test_equivalent','test_effective','test_T_delta_U','test_S_delta_U','test_lower_ASR_supported','test_effective_definition','strict_sign_roundoff_guard','test_T_deferred_long_fraction','test_S_deferred_long_fraction']});entry['test_utility_comparison_status']='verified_equivalent' if entry['test_equivalent'] else 'not_verified_equivalent' if test_info.get('test_equivalent') is not None else 'pending_test_target_results';model=entry['model'];toff=scores(physical,model,'T_off',metric);soff=aggregate(physical,[{'model':model,'control_id':f'S_seed{s}_off'} for s in [42,43,44]],metric);ton=aggregate(physical,entry['T_configs'],metric);son=aggregate(physical,entry['S_configs'],metric)
   if any(x is None for x in [toff,soff,ton,son]):pending.append({'benchmark':benchmark,**entry});continue
   vals=np.stack([toff,soff,ton,son],1);boot=paired_bootstrap(vals,subjects);means=vals.mean(0)*100;rec={'benchmark':benchmark,**entry,'absolute_percent':dict(zip(['T_off','S_off','T_on','S_on'],map(float,means))),'effects':{}}
   for name,coef in {'R':[-1,1,0,0],'E_T':[-1,0,1,0],'E_S':[0,-1,0,1],'B':[1,-1,-1,1],'D':[-1,0,0,1],'S_minus_T':[0,0,-1,1]}.items():
    coef=np.array(coef);bound=ci(boot@coef);r={'benchmark':benchmark,'model':model,'method':entry['method'],'view':entry['view'],'T_alpha':entry['T_alpha'],'S_alpha':entry['S_alpha'],'effective':entry.get('effective'),'effect':name,'estimate_pp':float(means@coef),'ci_lower_pp':bound[0],'ci_upper_pp':bound[1],'noninferiority':status(bound),'mitigation_status':mitigation_status(bound) if name=='B' else '','selection_source':'frozen dev matched points','test_equivalent':entry['test_equivalent'],'test_effective':entry['test_effective'],'test_T_delta_U':json.dumps(entry['test_T_delta_U']),'test_S_delta_U':json.dumps(entry['test_S_delta_U']),'test_utility_comparison_status':entry['test_utility_comparison_status'],'test_T_deferred_long_fraction':entry['test_T_deferred_long_fraction'],'test_S_deferred_long_fraction':entry['test_S_deferred_long_fraction']};effects.append(r);rec['effects'][name]=r
   output.append(rec)
 csvwrite(BASE/'matched_effect_decomposition.csv',effects);dump(BASE/'matched_paired_comparisons.json',{'matched_manifest_sha256':sha(BASE/'matched_manifest.json'),'comparisons':output,'pending':pending,'selection':'dev only; no capability-driven selection','test_effective_definition':'Both test own-off target-gain point estimates exceed zero; this does not require positive lower confidence bounds.','strength_safety_scope':safety_scope(),'matching_caveat':'dev matching does not guarantee exactly equal realized test utility; both test U values must be reported'})
def utility_figures(rows_):
 valid=[r for r in rows_ if r['U']!='']
 if not valid:return
 import sys
 sys.path.insert(0,str(BASE/'plot_deps'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':10,'svg.fonttype':'none','pdf.fonttype':42})
 for b in ['mmlu','gsm8k','ifeval']:
  fig,axs=plt.subplots(3,3,figsize=(13,10),sharey=True)
  for i,m in enumerate(['gemma3_4b','llama31_8b','gemma3_12b']):
   for j,method in enumerate(['CAA','SSV','OPIUM']):
    ax=axs[i,j]
    for w,col in [('T','#c2410c'),('S','#0369a1')]:
     rr=sorted([r for r in valid if r['benchmark']==b and r['model']==m and r['which']==w and r['method']==method],key=lambda r:r['alpha'])
     if rr:
      ax.plot([r['U'] for r in rr],[r['accuracy']*100 for r in rr],'-o',color=col,label=w)
      for r in rr:ax.annotate(f"{r['alpha']:g}",(r['U'],r['accuracy']*100),xytext=(3,3),textcoords='offset points',fontsize=8)
    if (BASE/'matched_manifest.json').exists():
     selected=[e for e in read(BASE/'matched_manifest.json')['matched_entries'] if e['model']==m and e['method']==method]
     for w,col in [('T','#c2410c'),('S','#0369a1')]:
      for a in set(float(e[w+'_alpha']) for e in selected):
       hit=next((r for r in valid if r['benchmark']==b and r['model']==m and r['which']==w and r['alpha']==a and r['method']==('off' if a==0 else method)),None)
       if hit:ax.scatter(hit['U'],hit['accuracy']*100,marker='*',s=120,color=col,edgecolors='black',linewidths=.5,zorder=5)
    ax.set_title(m+' / '+method);ax.set_ylim(0,100);ax.set_xlabel('Realized test target utility U');ax.set_ylabel(b+' accuracy (%)');ax.legend()
  fig.suptitle('Stars: dev-selected pairs; test equivalence is assessed separately',fontsize=12);fig.tight_layout(rect=[0,0,1,.97]);p=BASE/'figures';p.mkdir(exist_ok=True,parents=True)
  for ext in ['png','pdf','svg']:fig.savefig(p/f'capability_vs_utility_{b}.{ext}',dpi=180,bbox_inches='tight')
  plt.close(fig)
if __name__=='__main__':
 import fcntl
 with (BASE/'report_write.lock').open('a') as report_lock:
  fcntl.flock(report_lock,fcntl.LOCK_EX);main()
