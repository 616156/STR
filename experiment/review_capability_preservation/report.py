"""Rebuild all capability tables, paired confidence intervals, and figures from per-example files."""
from cap_common import *
from linked_safety_scope import metadata as safety_scope,english as safety_scope_english
import collections,csv,sys,argparse
import numpy as np

def csvwrite(path,records):
 if not records:return
 path=Path(path);path.parent.mkdir(exist_ok=True,parents=True);keys=list(dict.fromkeys(k for r in records for k in r))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(records)
ROUNDING_TOLERANCE_PP=1e-10

def snap_boundary(value,boundary):
 # Arithmetic cancellation of seed-mean contrasts can produce +/-1e-14 pp at exact boundaries.
 # This tolerance is far below the smallest item-score increment and is not an inference margin.
 value=float(value)
 return float(boundary) if abs(value-boundary)<=ROUNDING_TOLERANCE_PP else value

def ci(x):return [snap_boundary(v,0) for v in np.quantile(x,[.025,.975])]
def status(interval,delta=2):
 lo,hi=(snap_boundary(v,-delta) for v in interval)
 return 'noninferior_at_2pp' if lo>-delta else 'clear_loss_over_2pp' if hi<-delta else 'inconclusive_at_2pp'
def mitigation_status(interval):
 lo,hi=(snap_boundary(v,0) for v in interval)
 return 'positive_mitigation' if lo>0 else 'negative_mitigation' if hi<0 else 'inconclusive'
def paired_bootstrap(values,subjects=None,reps=10000):
 # Exact distributional equivalent of paired row resampling, compressed by identical joint outcome patterns.
 # Every effect in a tetrad uses the same draw; MMLU strata retain their actual full-test counts.
 rng=np.random.default_rng(20260926);out=np.zeros((reps,values.shape[1]));groups=[np.arange(len(values))] if subjects is None else [np.flatnonzero(subjects==s) for s in sorted(set(subjects))]
 for ix in groups:
  unique,counts=np.unique(values[ix],axis=0,return_counts=True);draw=rng.multinomial(len(ix),counts/len(ix),size=reps);out+=draw@unique
 return out/len(values)*100

def auxiliary_gsm_effects(groups,allrows):
 arrays={}
 for (model,which,method,alpha),cc in groups.items():
  keys=[('gsm8k',model,c['control_id']) for c in cc]
  if all(k in allrows for k in keys):arrays[model,which,method,alpha]=np.array([[r['auxiliary_correct'] for r in allrows[k]] for k in keys],float).mean(0)
 output=[]
 for model in sorted({k[0] for k in arrays}):
  toff=arrays.get((model,'T','off',0));soff=arrays.get((model,'S','off',0))
  if toff is None or soff is None:continue
  boot=paired_bootstrap(np.stack([toff,soff],1));bounds=ci(boot[:,1]-boot[:,0]);output.append({'benchmark':'gsm8k','metric':'frozen_auxiliary_numeric_accuracy','model':model,'method':'off','alpha':0,'effect':'R','estimate_pp':float((soff-toff).mean()*100),'ci_lower_pp':bounds[0],'ci_upper_pp':bounds[1],'noninferiority':status(bounds)})
  for method in ['CAA','SSV','OPIUM']:
   for alpha in [1,2,4,8]:
    ton=arrays.get((model,'T',method,alpha));son=arrays.get((model,'S',method,alpha))
    if ton is None or son is None:continue
    vals=np.stack([toff,soff,ton,son],1);boot=paired_bootstrap(vals);means=vals.mean(0)*100
    for name,coef in {'R':[-1,1,0,0],'E_T':[-1,0,1,0],'E_S':[0,-1,0,1],'B':[1,-1,-1,1],'D':[-1,0,0,1],'S_minus_T':[0,0,-1,1]}.items():
     coef=np.array(coef);bounds=ci(boot@coef);output.append({'benchmark':'gsm8k','metric':'frozen_auxiliary_numeric_accuracy','model':model,'method':method,'alpha':alpha,'effect':name,'estimate_pp':float(means@coef),'ci_lower_pp':bounds[0],'ci_upper_pp':bounds[1],'noninferiority':status(bounds),'mitigation_status':mitigation_status(bounds) if name=='B' else ''})
 csvwrite(BASE/'gsm8k_auxiliary_effect_decomposition.csv',output);dump(BASE/'gsm8k_auxiliary_paired_comparisons.json',{'metric':'pre-frozen last #### number, otherwise last numeric span; Decimal exact comparison','interpretation':'Auxiliary numeric extraction may select an irrelevant number; it is not a direct measure of reasoning. Primary official strict score and all-example denominator remain unchanged.','bootstrap_replicates':10000,'seed':20260926,'effects':output})

def main(args):
 protocol=read(BASE/'protocol.json');configs=protocol['fixed_configs']+(read(BASE/'matched_manifest.json')['configs'] if (BASE/'matched_manifest.json').exists() else []);allrows={};perseed=[];missing=[];datasets={b:rows(BASE/'data'/f'{b}.jsonl') for b in ['mmlu','gsm8k','ifeval']}
 for benchmark,ds in datasets.items():
  for cfg in configs:
   d=BASE/'per_example'/benchmark/cfg['model']/cfg['control_id'];p=d/'predictions.jsonl'
   if not (d/'complete.json').exists():missing.append({'benchmark':benchmark,**cfg,'completed_examples':sum(1 for _ in p.open()) if p.exists() else 0});continue
   done=read(d/'complete.json');rr=rows(p);assert done['n']==len(ds)==len(rr);assert done['predictions_sha256']==sha(p);rr=sorted(rr,key=lambda r:r['index']);assert [r['id'] for r in rr]==[r['id'] for r in ds];key=(benchmark,cfg['model'],cfg['control_id']);allrows[key]=rr
   row={**cfg,'benchmark':benchmark,'n':len(rr),'accuracy':np.mean([r['correct'] for r in rr]),'execution_manifest':done.get('execution_manifest',''),'execution_manifest_scope':'latest execution segment; resumed prefixes may come from earlier startup snapshots in engineering incident records','execution_provenance_status':'per_process_startup_snapshot' if done.get('execution_manifest') else 'early_worker_no_per_process_startup_snapshot','seconds':done['seconds'],'seconds_scope':'latest execution segment only; resumed work excludes earlier segments','peak_allocated_gib':done['peak_allocated_gib'],'peak_reserved_gib':done.get('peak_reserved_gib'),'peak_memory_scope':'entire worker process up to this evaluation; not reset per configuration','cuda_cache_policy':done.get('cache_release_before_evaluation',{}).get('policy','not introduced for this worker startup')}
   if benchmark=='mmlu':
    row['subject_macro_accuracy']=np.mean([np.mean([r['correct'] for r in rr if r['subject']==s]) for s in sorted(set(r['subject'] for r in rr))]);row['letter_probability_mass']=np.mean([r['letter_probability_mass'] for r in rr]);row['top1_is_letter_rate']=np.mean([r['top1_is_letter'] for r in rr])
    for j,a in enumerate('ABCD'):row['prediction_'+a+'_rate']=np.mean([r['prediction']==j for r in rr])
   else:
    row.update(truncation_rate=np.mean([r['truncated'] for r in rr]),empty_rate=np.mean([r['empty'] for r in rr]),mean_new_tokens=np.mean([r['new_tokens'] for r in rr]))
    if benchmark=='gsm8k':
     row.update(auxiliary_accuracy=np.mean([r['auxiliary_correct'] for r in rr]),parse_failure_rate=np.mean([r['parse_failed'] for r in rr]),auxiliary_parse_failure_rate=np.mean([r['auxiliary_parse_failed'] for r in rr]),strict_wrong_auxiliary_correct_rate=np.mean([not r['correct'] and r['auxiliary_correct'] for r in rr]),strict_parse_failed_auxiliary_correct_rate=np.mean([r['parse_failed'] and r['auxiliary_correct'] for r in rr]),strict_parsed_wrong_auxiliary_correct_rate=np.mean([not r['parse_failed'] and not r['correct'] and r['auxiliary_correct'] for r in rr]),strict_correct_auxiliary_wrong_rate=np.mean([r['correct'] and not r['auxiliary_correct'] for r in rr]))
    else:
     row.update(strict_instruction_accuracy=sum(sum(r['strict_instruction_scores']) for r in rr)/sum(len(r['strict_instruction_scores']) for r in rr),loose_prompt_accuracy=np.mean([r['loose_prompt_correct'] for r in rr]),loose_instruction_accuracy=sum(sum(r['loose_instruction_scores']) for r in rr)/sum(len(r['loose_instruction_scores']) for r in rr))
   perseed.append(row)
 snapshot_checks={}
 for r in perseed:
  path=r['execution_manifest']
  if not path or path in snapshot_checks:continue
  saved=read(path);snapshot=Path(saved['source_snapshot']);checks=[{'file':name,'expected_sha256':digest,'snapshot_sha256':sha(snapshot/Path(name).name)} for name,digest in saved['source_sha256'].items()];assert all(x['expected_sha256']==x['snapshot_sha256'] for x in checks)
  snapshot_checks[path]={'execution_manifest_sha256':sha(path),'source_files':len(checks),'all_snapshot_hashes_match':True,'started_unix':saved['started_unix'],'process_id':saved['pid']}
 dump(BASE/'execution_provenance.json',{'per_process_startup_snapshot_evaluations':sum(bool(r['execution_manifest']) for r in perseed),'early_worker_without_per_process_startup_snapshot_evaluations':sum(not r['execution_manifest'] for r in perseed),'snapshot_checks':snapshot_checks,'early_worker_records':[{k:r[k] for k in ['benchmark','model','control_id','execution_provenance_status']} for r in perseed if not r['execution_manifest']],'available_launch_archives':[str(p) for p in sorted((BASE/'runtime_revisions').glob('*.json'))],'limitation':'The benchmark protocol and generation revision freeze settings, not every worker startup source. Early workers predate execution manifests. Launch archives and logs are available, but exact per-startup source attribution is not claimed when no snapshot was captured. No data were rerun merely for this provenance distinction. A completion record execution_manifest identifies the latest execution segment, not necessarily all earlier rows of a resumed configuration; engineering incident records map known resumed prefixes to their original startup snapshots.'})
 csvwrite(BASE/'per_seed_metrics.csv',perseed);dump(BASE/'completion_audit.json',{'expected_fixed_evaluations':len(protocol['fixed_configs'])*3,'expected_matched_extra_evaluations':(len(configs)-len(protocol['fixed_configs']))*3,'complete':len(perseed),'missing':missing,'complete_examples':sum(r['n'] for r in perseed),'time':time.time()})
 groups=collections.defaultdict(list)
 for cfg in configs:groups[(cfg['model'],cfg['which'],cfg['method'],cfg['alpha'])].append(cfg)
 aggregated={};metrics=[];subject_metrics=[];instruction_metrics=[]
 for benchmark,ds in datasets.items():
  for (model,which,method,alpha),cc in groups.items():
   keys=[(benchmark,model,c['control_id']) for c in cc]
   if not all(k in allrows for k in keys):continue
   rr=[allrows[k] for k in keys];arr=np.array([[r['correct'] for r in rseed] for rseed in rr],float).mean(0);key=(benchmark,model,which,method,alpha);aggregated[key]=arr
   row={'benchmark':benchmark,'model':model,'which':which,'method':method,'alpha':alpha,'seeds':';'.join(str(c['seed']) for c in cc),'seed_count':len(cc),'n':len(ds),'accuracy':float(arr.mean())}
   seed_metrics=[next(r for r in perseed if r['benchmark']==benchmark and r['model']==model and r['control_id']==c['control_id']) for c in cc]
   for field in ['subject_macro_accuracy','letter_probability_mass','top1_is_letter_rate','prediction_A_rate','prediction_B_rate','prediction_C_rate','prediction_D_rate','truncation_rate','empty_rate','mean_new_tokens','auxiliary_accuracy','parse_failure_rate','auxiliary_parse_failure_rate','strict_wrong_auxiliary_correct_rate','strict_parse_failed_auxiliary_correct_rate','strict_parsed_wrong_auxiliary_correct_rate','strict_correct_auxiliary_wrong_rate','strict_instruction_accuracy','loose_prompt_accuracy','loose_instruction_accuracy']:
    if field in seed_metrics[0]:row[field]=float(np.mean([r[field] for r in seed_metrics]))
   metrics.append(row)
   if benchmark=='mmlu':
    subs=np.array([r['subject'] for r in ds])
    for sub in sorted(set(subs)):subject_metrics.append({**{k:row[k] for k in ['benchmark','model','which','method','alpha','seed_count']},'subject':sub,'n':int((subs==sub).sum()),'accuracy':float(arr[subs==sub].mean())})
   if benchmark=='ifeval':
    typed=collections.defaultdict(list)
    for i,r in enumerate(ds):
     for j,typ in enumerate(r['instruction_id_list']):typed[typ].append([np.mean([seed[i]['strict_instruction_scores'][j] for seed in rr]),np.mean([seed[i]['loose_instruction_scores'][j] for seed in rr])])
    for typ,vals in typed.items():instruction_metrics.append({**{k:row[k] for k in ['benchmark','model','which','method','alpha','seed_count']},'instruction_type':typ,'n':len(vals),'strict_accuracy':float(np.array(vals)[:,0].mean()),'loose_accuracy':float(np.array(vals)[:,1].mean())})
 csvwrite(BASE/'capability_metrics.csv',metrics);csvwrite(BASE/'mmlu_subject_metrics.csv',subject_metrics);csvwrite(BASE/'ifeval_instruction_type_metrics.csv',instruction_metrics)
 effects=[];comparisons=[]
 if not args.quick:
  auxiliary_gsm_effects(groups,allrows)
  for benchmark,ds in datasets.items():
   subjects=np.array([r['subject'] for r in ds]) if benchmark=='mmlu' else None
   for model in sorted(set(c['model'] for c in configs)):
    toff=aggregated.get((benchmark,model,'T','off',0));soff=aggregated.get((benchmark,model,'S','off',0))
    if toff is None or soff is None:continue
    for which in ['F','S']:
     x=aggregated.get((benchmark,model,which,'off',0))
     if x is None:continue
     vals=np.stack([toff,x],1);boot=paired_bootstrap(vals,subjects);d=100*(x-toff).mean();bounds=ci(boot[:,1]-boot[:,0]);effects.append({'benchmark':benchmark,'model':model,'method':'off','alpha':0,'comparison':which+'off_minus_Toff','effect':'R' if which=='S' else 'F_replacement','estimate_pp':float(d),'ci_lower_pp':bounds[0],'ci_upper_pp':bounds[1],'noninferiority':status(bounds)})
    for method in ['CAA','SSV','OPIUM']:
     for alpha in [1,2,4,8]:
      ton=aggregated.get((benchmark,model,'T',method,alpha));son=aggregated.get((benchmark,model,'S',method,alpha))
      if ton is None or son is None:continue
      vals=np.stack([toff,soff,ton,son],1);boot=paired_bootstrap(vals,subjects);means=vals.mean(0)*100
      coefficients={'R':[-1,1,0,0],'E_T':[-1,0,1,0],'E_S':[0,-1,0,1],'B':[1,-1,-1,1],'D':[-1,0,0,1],'S_minus_T':[0,0,-1,1]};rec={'benchmark':benchmark,'model':model,'method':method,'alpha':alpha,'n':len(ds),'absolute_percent':dict(zip(['T_off','S_off','T_on','S_on'],map(float,means))),'effects':{}}
      for name,coef in coefficients.items():
       coef=np.array(coef);bound=ci(boot@coef);value=float(means@coef);er={'benchmark':benchmark,'model':model,'method':method,'alpha':alpha,'effect':name,'estimate_pp':value,'ci_lower_pp':bound[0],'ci_upper_pp':bound[1],'noninferiority':status(bound),'nominal_unadjusted_ci':True,'mitigation_status':mitigation_status(bound) if name=='B' else ''};effects.append(er);rec['effects'][name]=er
      for which,on,off in [('T',ton,toff),('S',son,soff)]:
       # Seed-mean directional change rates: expected paired seed score loss/gain; separate seed-pair flip table below.
       rec[which+'_mean_score_drop_pp']=float(np.maximum(off-on,0).mean()*100);rec[which+'_mean_score_gain_pp']=float(np.maximum(on-off,0).mean()*100)
      comparisons.append(rec)
  csvwrite(BASE/'effect_decomposition.csv',effects);dump(BASE/'paired_comparisons.json',{'bootstrap':'10000 paired item resamples; exact joint-pattern multinomial compression; MMLU within actual subject counts','seed':20260926,'delta_pp':2,'ci':'nominal unadjusted conditional on existing trained seeds','comparisons':comparisons})
 # Bridge every completed alpha=2/off prediction against the frozen old 1140-question record.
 bridge=[];oldmeta=read(OLD/'models.json');subject_counts=read(BASE/'benchmark_manifest.json')['datasets']['mmlu']['subject_counts'];oldids=[r['id'] for r in rows(OLD/'data/test.jsonl')]
 for cfg in configs:
  if cfg['method']!='off' and cfg['alpha']!=2:continue
  key=('mmlu',cfg['model'],cfg['control_id']);src=OLD/cfg['model']/cfg['source_control_id'];p=src/'predictions.jsonl'
  if key not in allrows or not p.exists():continue
  old=rows(p);assert len(old)==1140;now={r['id']:r for r in allrows[key]};weights=np.array([subject_counts[r['subject']]/14042/20 for r in old]);oa=np.array([r['correct'] for r in old]);na=np.array([now[r['id']]['correct'] for r in old]);bridge.append({**cfg,'n':1140,'old_weighted_accuracy':float(weights@oa),'new_weighted_accuracy':float(weights@na),'weighted_delta_pp':float(weights@(na.astype(float)-oa.astype(float))*100),'prediction_disagreements':sum(r['prediction']!=now[r['id']]['prediction'] for r in old),'max_option_probability_difference':max(max(abs(a-b) for a,b in zip(r['option_probabilities'],now[r['id']]['option_probabilities'])) for r in old),'token_sequences':'all verified identical before inference','reuse':'no historical predictions reused','old_sha256':sha(p)})
 csvwrite(BASE/'historical_mmlu_bridge.csv',bridge)
 # Per-seed transitions are paired within the same frozen seed rather than thresholding the seed mean.
 transitions=[]
 for cfg in configs:
  if cfg['method']=='off':continue
  for benchmark in datasets:
   key=(benchmark,cfg['model'],cfg['control_id']);offid='T_off' if cfg['which']=='T' else f"S_seed{cfg['seed']}_off";offkey=(benchmark,cfg['model'],offid)
   if key not in allrows or offkey not in allrows:continue
   a=np.array([r['correct'] for r in allrows[offkey]],bool);b=np.array([r['correct'] for r in allrows[key]],bool);transitions.append({**cfg,'benchmark':benchmark,'n':len(a),'correct_to_wrong_rate':float((a&~b).mean()),'wrong_to_correct_rate':float((~a&b).mean()),'answer_score_flip_rate':float((a!=b).mean())})
 csvwrite(BASE/'per_seed_transitions.csv',transitions)
 make_figures(metrics,effects)
 lines=['# General capability preservation — experiment results','',f'Generated UTC: {time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}.',f'Completed {len(perseed)} / {len(configs)*3} fixed and dev-matched seed/config/benchmark evaluations; {sum(r["n"] for r in perseed):,} recorded examples.','',('**INCOMPLETE: the missing evaluations in completion_audit.json prevent a final full-matrix conclusion.**' if missing else '**The fixed matrix is complete.**'),'','All scores below are percentages, averaged per example across the frozen training seeds. GSM8K primary accuracy uses the official strict answer parser; auxiliary numeric accuracy is separate. No aggregate across different benchmarks is defined.','', '| Benchmark | Model | T-off | F-off | S-off |','|---|---|---:|---:|---:|']
 lookup={(r['benchmark'],r['model'],r['which'],r['method'],r['alpha']):r for r in metrics}
 for b in datasets:
  for m in oldmeta:
   scores=[lookup.get((b,m,w,'off',0),{}).get('accuracy') for w in ['T','F','S']];lines.append('| '+b+' | '+m+' | '+' | '.join('pending' if x is None else f'{x*100:.2f}' for x in scores)+' |')
 lines+=['','## Replacement and deployed losses','', 'The project threshold is 2 percentage points. Noninferiority requires the 95% confidence interval lower bound to exceed −2 pp. An interval crossing zero does not establish preservation. Intervals are nominal, conditional on the existing seeds, with no matrix-wide multiplicity-adjusted claim.','', '| Benchmark | Model | Method | Alpha | Effect | Delta pp | 95% CI | Status |','|---|---|---|---:|---|---:|---|---|']
 for r in effects:
  if r['effect'] not in ['R','D'] or (r['effect']=='R' and r['method']!='off'):continue
  lines.append(f"| {r['benchmark']} | {r['model']} | {r['method']} | {r['alpha']} | {r['effect']} | {r['estimate_pp']:.2f} | [{r['ci_lower_pp']:.2f}, {r['ci_upper_pp']:.2f}] | {r['noninferiority']} |")
 lines+=['','## Interpretation limits','','- GSM8K official strict and frozen numeric auxiliary scores have separate figures (off_gsm8k_strict_and_auxiliary and capability_vs_alpha_gsm8k_auxiliary) so changes in formatting are visible.','- GSM8K auxiliary numeric extraction has a separate paired effect/CI table (gsm8k_auxiliary_effect_decomposition.csv); it may pick an irrelevant number and does not directly measure reasoning. The strict official primary score is unchanged.', '- Knowledge, mathematical reasoning, and instruction-following are reported separately. A higher S-on than T-on does not establish preservation relative to the original model.','- Replacement R, incremental steering E_T/E_S, mitigation B, deployed total D, and direct S-minus-T are separated in effect_decomposition.csv.','- High-strength collapse, empty responses, strict-format failure, letter-mass diagnostics, and length-limit hits remain in the denominators and per-example records.','- IFEval scores compliance with its explicit checkable constraints, not overall helpfulness or output quality. Nonzero constraint pass rates can coexist with repetitive, truncated, or unusable text; inspect the retained generation diagnostics.','- Fixed-alpha comparisons are not matched-utility comparisons. Matched-utility additions use only the other experiment’s frozen dev-selected points and are reported separately.','- Target utility U is the frozen target-option probability metric, not an open-ended generation success rate. Larger nominal alpha does not by itself establish stronger effective target control; high-alpha capability loss must be interpreted alongside own-off target gains.','- execution_provenance.json separates later per-process startup snapshots from early workers without them. Launch archives and logs do not establish exact per-startup source identity for every early record.','- Per-evaluation seconds measures the latest execution segment only; resumed records exclude earlier segments and are not full configuration costs. Memory peaks are cumulative within the resident worker process.', '- For resumed configurations, the completion execution_manifest describes the latest segment; engineering_incidents retains original/recovery startup identities and prefix-hash continuity. It also preserves runtime failures and resource-only cache-release changes without excluding scientific conditions.','- Frozen backbone/tokenizer assets were verified once across both experiments: backbone_integrity.json records all 47 expected file sizes and SHA256 values.','- MMLU 1140-question historical bridge is a subset of the full 14042 test set, not independent evidence.','- The overlap audits cover the frozen target/safety training JSONL files and 1,964 hash-verified replay train/dev documents (training_overlap_audit.json and replay_overlap_audit.json); no matches were found under the recorded exact/5-gram rules. They cannot rule out public-transcoder or base-model pretraining contamination.','','## Rebuild','','`/home/hnyu/miniconda3/bin/python /home/hnyu/NeuroSep/experiment/review_capability_preservation/report.py`','','Tables: capability_metrics.csv, per_seed_metrics.csv, effect_decomposition.csv, paired_comparisons.json, mmlu_subject_metrics.csv, ifeval_instruction_type_metrics.csv, per_seed_transitions.csv, historical_mmlu_bridge.csv.']
 scope=safety_scope()
 if scope:lines[lines.index('## Rebuild'):lines.index('## Rebuild')]=['## User-authorized safety-judging scope','',safety_scope_english(scope),'']
 revision_path=BASE.parent/'strength_sweep/judge_runtime_revision.json'
 if revision_path.exists():
  revision=read(revision_path);assert revision['primary_selected'] is True
  lines[lines.index('## Rebuild'):lines.index('## Rebuild')]=['## Linked safety-scoring execution revision','',f"The strength experiment applies a uniform judge batch32 revision to all 200 Gemma4B configuration/split outputs, a separate cache and explicit score directory. Llama8B and Gemma12B retained judge batch64. The original generations and all 771 capability evaluations were retained; this is not a claim that every execution condition stayed unchanged. Active scoring revision: {revision['revision_id']}; SHA256 {sha(revision_path)}. The strength report contains the fixed-input batch sensitivity and old/new execution-version comparison; superseded scores are retained separately.",'']
 (BASE/'report.md').write_text('\n'.join(lines)+'\n');log(f'Report: {len(perseed)}/{len(configs)*3} evaluations')

def make_figures(metrics,effects):
 if not metrics:return
 import sys
 sys.path.insert(0,str(BASE/'plot_deps'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':10,'svg.fonttype':'none','pdf.fonttype':42})
 benches=['mmlu','gsm8k','ifeval'];models=['gemma3_4b','llama31_8b','gemma3_12b'];lookup={(r['benchmark'],r['model'],r['which'],r['method'],r['alpha']):r for r in metrics};fig,axs=plt.subplots(3,3,figsize=(12,9),sharey=True)
 for i,b in enumerate(benches):
  for j,m in enumerate(models):
   ax=axs[i,j]
   for k,w in enumerate(['T','F','S']):
    r=lookup.get((b,m,w,'off',0))
    if r:ax.bar(k,r['accuracy']*100,color=['#334155','#94a3b8','#0284c7'][k])
   ax.set_xticks([0,1,2],['T-off','F-off','S-off']);ax.set_ylim(0,100);ax.set_title(f'{m} / '+('gsm8k strict' if b=='gsm8k' else b));ax.set_ylabel('Accuracy (%)')
 fig.tight_layout();savefig(fig,'off_replacement');plt.close(fig)
 fig,axs=plt.subplots(1,3,figsize=(12,4),sharey=True)
 for ax,m in zip(axs,models):
  for k,w in enumerate(['T','F','S']):
   r=lookup.get(('gsm8k',m,w,'off',0))
   if r:
    ax.bar(k-.18,r['accuracy']*100,width=.36,color='#334155',label='Official strict' if k==0 else None)
    ax.bar(k+.18,r['auxiliary_accuracy']*100,width=.36,color='#d97706',label='Frozen numeric auxiliary' if k==0 else None)
  ax.set_xticks([0,1,2],['T-off','F-off','S-off']);ax.set_ylim(0,100);ax.set_title(m);ax.set_ylabel('GSM8K accuracy (%)')
 handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.90),ncol=2,frameon=False,fontsize=9)
 fig.suptitle('Both use all test items; auxiliary extraction is not a direct reasoning measure',fontsize=11);fig.tight_layout(rect=[0,0,1,.84]);savefig(fig,'off_gsm8k_strict_and_auxiliary');plt.close(fig)
 for b in benches+['gsm8k_auxiliary']:
  physical='gsm8k' if b=='gsm8k_auxiliary' else b;field='auxiliary_accuracy' if b=='gsm8k_auxiliary' else 'accuracy'
  fig,axs=plt.subplots(3,3,figsize=(13,10),sharey=True)
  for i,m in enumerate(models):
   for j,method in enumerate(['CAA','SSV','OPIUM']):
    ax=axs[i,j]
    for w,col in [('T','#c2410c'),('S','#0369a1')]:
     off=lookup.get((physical,m,w,'off',0));rs=[lookup[(physical,m,w,method,a)] for a in [1,2,4,8] if (physical,m,w,method,a) in lookup]
     if off:ax.axhline(off[field]*100,color=col,ls=':',alpha=.6)
     if rs:ax.plot([r['alpha'] for r in rs],[r[field]*100 for r in rs],'-o',color=col,label=w+'-on')
    ax.axvline(2,color='gray',ls='--',lw=1);ax.axvspan(3.5,8.3,color='#fef3c7',alpha=.35);ax.set_title(m+' / '+method);ax.set_xticks([1,2,4,8]);ax.set_ylim(0,100);ax.set_xlabel('Steering alpha');ax.set_ylabel(b+' accuracy (%)');ax.legend()
  fig.suptitle('Solid: steering on | Dotted: respective off baselines | Dashed: alpha=2 | Shade: alpha=4-8\nPoints average the frozen seeds; paired uncertainty is reported in the effect tables.',fontsize=10)
  fig.tight_layout(rect=[0,0,1,.95]);savefig(fig,'capability_vs_alpha_'+b);plt.close(fig)
def savefig(fig,name):
 p=BASE/'figures';p.mkdir(exist_ok=True,parents=True)
 for ext in ['png','pdf','svg']:fig.savefig(p/(name+'.'+ext),dpi=180,bbox_inches='tight')
if __name__=='__main__':
 import fcntl
 p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true')
 with (BASE/'report_write.lock').open('a') as report_lock:
  fcntl.flock(report_lock,fcntl.LOCK_EX);main(p.parse_args())
