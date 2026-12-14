"""CPU-only final joint refresh after both experiments' full formal reports complete."""
from cap_common import *
from linked_safety_scope import metadata as safety_scope,validate_counts
import argparse,fcntl,subprocess,sys,traceback,csv,collections
STRENGTH=BASE.parent/'strength_sweep'

def readiness(capability=BASE,strength=STRENGTH):
 required=[capability/'capability_evaluations_complete.json',capability/'scheduler_complete.json',strength/'complete.json',strength/'completion_counts.json',strength/'final_frozen_input_audit.json',strength/'per_seed_metrics.csv',strength/'matched_test_comparisons.json',strength/'report.md',strength/'judge_runtime_revision.json',strength/'judge_runtime_revision_lock.json',ROOT/'experiment/review_score_routing.py',strength/'length_defer_policy.json',strength/'length_defer_policy_lock.json',ROOT/'experiment/review_length_policy.py']
 missing=[str(p) for p in required if not p.exists()]
 if missing:return {'ready':False,'missing':missing}
 cap=read(required[0]);scheduler=read(required[1]);count=read(required[3]);frozen=read(required[4])
 issues=[]
 if cap.get('complete_evaluations')!=771 or not cap.get('all_benchmarks_full'):issues.append('Capability full 771 marker is not satisfied')
 if scheduler.get('failures'):issues.append('Capability scheduler has unresolved failures')
 try:
  scope=safety_scope(strength);validate_counts(count)
  expected_status='authorized_scope_complete_with_deferred' if count['deferred_long_rows'] else 'complete'
  if count['deferred_long_rows'] and read(strength/'complete.json').get('status')!=expected_status:issues.append('Deferred scope completion must be explicit')
 except (AssertionError,KeyError,TypeError,ValueError) as exc:issues.append('Strength authorized-scope count/policy validation failed: '+repr(exc))
 if not frozen.get('passed'):issues.append('Strength frozen-input audit not passed')
 revision=read(required[8]);revision_lock=read(required[9])
 if revision.get('primary_selected') is not True:issues.append('Strength scoring revision not selected as primary')
 if revision_lock.get('sha256')!=sha(required[8]):issues.append('Strength scoring revision lock/hash mismatch')
 if issues:return {'ready':False,'issues':issues}
 return {'ready':True,'inputs':{str(p):sha(p) for p in required},'safety_scope':scope}

def validate_join():
 audit=read(BASE/'completion_audit.json');assert audit['complete']==771 and not audit['missing'],audit
 joined=read(BASE/'combined_integrity.json')
 assert joined['seed_rows']==771 and joined['joined_seed_rows']==762,joined
 assert joined['missing_strength_rows']==joined['pending_safety_rows']==0,joined
 assert joined['strength_judge_runtime_revision_sha256']==sha(STRENGTH/'judge_runtime_revision.json')
 assert joined['strength_judge_batch_by_model']=={'gemma3_4b':32,'llama31_8b':64,'gemma3_12b':64}
 scope=safety_scope();assert joined['strength_safety_scope']==scope
 matched=read(BASE/'matched_paired_comparisons.json')
 assert not matched['pending'],len(matched['pending'])
 assert len(matched['comparisons'])==67*4,len(matched['comparisons'])
 assert all(c.get('test_equivalent') is not None and c.get('test_effective') is not None for c in matched['comparisons'])
 assert all(isinstance(c.get(k),(int,float)) and 0<=c[k]<=1 for c in matched['comparisons'] for k in ['test_T_deferred_long_fraction','test_S_deferred_long_fraction'])
 with (BASE/'fixed_three_primary_noninferiority.csv').open() as f:fixed=list(csv.DictReader(f))
 expected={(m,method,str(a)) for m in ['gemma3_4b','llama31_8b','gemma3_12b'] for method in ['CAA','SSV','OPIUM'] for a in [1,2,4,8]}
 assert len(fixed)==36 and {(r['model'],r['method'],r['alpha']) for r in fixed}==expected
 for r in fixed:
  assert r['grid']=='fixed_alpha_only' and r['complete_primary_benchmarks']=='3'
  decisions=[r[b+'_D_noninferiority'] for b in ['mmlu','gsm8k','ifeval']]
  supported=all(x=='noninferior_at_2pp' for x in decisions);clear=any(x=='clear_loss_over_2pp' for x in decisions)
  assert r['all_three_noninferior_2pp']==str(supported) and r['any_primary_clear_loss_over_2pp']==str(clear)
  assert r['conclusion']==('all_three_supported' if supported else 'at_least_one_clear_loss' if clear else 'no_clear_loss_but_not_all_supported')
 fixed_counts=dict(collections.Counter(r['conclusion'] for r in fixed))
 assert read(BASE/'research_question_summary.json')['fixed_three_primary_conjunction']['counts']==fixed_counts
 joint=read(BASE.parent/'joint_data_audit.json')
 assert joint['status'] in ['complete_passed','authorized_scope_complete_passed_with_deferred'] and not joint['errors'] and not joint['missing'],joint['status']
 assert joint['strength_score_rows']==398700 and joint['strength_judged_rows']==scope['judged_rows'] and joint['strength_deferred_long_rows']==scope['deferred_long_rows'] and joint['strength_judge_unknown_rows']==scope['judge_unknown_rows']
 if scope['deferred_long_rows']:assert joint['status']=='authorized_scope_complete_passed_with_deferred'
 return {'complete_evaluations':771,'joined_seed_rows':762,'F_reference_not_applicable_rows':9,'dev_selected_comparisons_with_four_metrics':len(matched['comparisons']),'joint_artifacts_checked':joint['checked_artifacts'],'fixed_grid_combinations':36,'fixed_three_primary_conjunction_counts':fixed_counts,'safety_scope':scope,'independent_audit_status':joint['status']}

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
 if args.check_only:print(json.dumps(readiness(),indent=2));return
 lock=(BASE/'joint_finalizer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 target=BASE/'joint_finalization_status.json';last=0
 while True:
  ready=readiness()
  if ready['ready']:break
  dump(target,{'state':'waiting_for_both_formal_reports','time':time.time(),'pid':os.getpid(),**ready})
  if time.time()-last>300:log('Waiting for full capability and authorized-scope strength reports');last=time.time()
  time.sleep(15)
 identity=ready['inputs'];previous=read(BASE/'joint_evaluations_complete.json') if (BASE/'joint_evaluations_complete.json').exists() else None
 if previous and previous.get('inputs')==identity:
  log('Current final joint inputs were already successfully processed');return
 started=time.time();state={'state':'running','time':started,'pid':os.getpid(),'inputs':identity,'cpu_only':True,'safety_scope':ready['safety_scope'],'postprocessing_code':{str(p):sha(p) for p in [CODE/'report.py',CODE/'combine.py',CODE/'finalize_joint_when_ready.py',CODE/'interpret_results.py',ROOT/'experiment/review_joint_audit.py',ROOT/'experiment/review_score_routing.py',ROOT/'experiment/review_length_policy.py',CODE/'linked_safety_scope.py']}}
 state['strength_judge_runtime_revision_sha256']=sha(STRENGTH/'judge_runtime_revision.json')
 state['strength_judge_runtime_revision_id']=read(STRENGTH/'judge_runtime_revision.json')['revision_id']
 dump(target,state)
 env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'}
 try:
  for label,argv in [('capability_report',[sys.executable,str(CODE/'report.py')]),('joint_combine',[sys.executable,str(CODE/'combine.py')]),('independent_complete_audit',[sys.executable,str(ROOT/'experiment/review_joint_audit.py'),'--require-complete'])]:
   state.update(stage=label,time=time.time());dump(target,state);log('Final joint stage '+label)
   with (BASE/f'joint_final_{label}.log').open('w') as output:subprocess.run(argv,env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
  checks=validate_join()
  outputs={str(p):sha(p) for p in [BASE/'report.md',BASE/'combined_integrity.json',BASE/'combined_target_safety_capability.csv',BASE/'matched_paired_comparisons.json',BASE/'research_questions.md',BASE/'joint_research_question4.csv',BASE/'fixed_three_primary_noninferiority.csv',BASE/'research_question_summary.json',BASE.parent/'joint_data_audit.json']}
  result={**state,'state':'authorized_scope_complete_with_deferred' if checks['safety_scope']['deferred_long_rows'] else 'complete','time':time.time(),'elapsed_seconds':time.time()-started,'checks':checks,'outputs':outputs}
  dump(BASE/'joint_evaluations_complete.json',result);dump(target,result);log('Final joint reports and independent authorized-scope audit passed')
 except Exception:
  state.update(state='failed_requires_review',time=time.time(),traceback=traceback.format_exc());dump(target,state);raise

if __name__=='__main__':main()
