"""Durable full V16.6 continuation. Test remains gated on all development artifacts."""
from selection import *
import argparse,traceback
ALL=['mcq','open','safety','math','quality']

def unique(configs):return list({c['control_id']:c for c in configs}.values())

def state(stage,**kwargs):dump(OUT/'pipeline_status.json',{'stage':stage,'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'test_started':(OUT/'test_started.json').exists(),**kwargs});log(stage)

def wait_flag(name):
    while not (OUT/name).exists():
        failed=[p for p in (OUT/'job_records').glob('*.json') if read(p).get('state')=='failed']
        if failed:raise RuntimeError('Prerequisite GPU job failed; inspect '+str(failed[0]))
        state('waiting_for_'+name)
        time.sleep(30)

def score(configs,datasets,stage,gpus,split='dev'):
    configs=unique(configs);jobs=[]
    for i in range(min(len(gpus),len(configs))):
        manifest=OUT/'score_manifests'/f'{split}_{stage}_{i}.json';dump(manifest,{'configs':configs[i::len(gpus)],'datasets':datasets,'split':split});jobs.append({'id':f'score_{split}_{stage}_{i}','argv':[PYTHON,BASE/'score_batch.py','--manifest',manifest]})
    run_jobs(jobs,gpus=gpus)

def evaluate(configs,datasets,stage,gpus,split='dev',judge=True):
    configs=unique(configs);run_jobs(eval_jobs(configs,datasets,stage,split),gpus=gpus)
    for c in configs:verify_outputs(c,split,datasets)
    if judge:score(configs,datasets,stage,gpus,split)

def auxiliary_grid(gpus):
    path=OUT/'selection/auxiliary_candidates.json'
    if (OUT/'auxiliary_grid_complete.json').exists():return read(path)
    det=[]
    for task in TASKS:
        for k,op in [(256,'add'),(64,'clip'),(1024,'clip')]:
            for b in RATIOS+REVERSE:det.append(deterministic(task,'Z','CAA',b,k,op))
    run_jobs(eval_jobs(det,['mcq'],'aux_curve'),gpus=gpus)
    # Identical optional extension criterion, applied to all three auxiliary variants per task.
    extension=[]
    for task in TASKS:
        if read(OUT/'selection/extension_rule.json')[task]['extend']:
            for k,op in [(256,'add'),(64,'clip'),(1024,'clip')]:
                for b in [16.,32.]:extension.append(deterministic(task,'Z','CAA',b,k,op))
    if extension:run_jobs(eval_jobs(extension,['mcq'],'aux_extension'),gpus=gpus);det+=extension
    train=[];jobs=[];bandlog=[]
    for fam,cs in families([c for c in det if c['ratio']>0]).items():
        base=U(fam[0],'S0');values={c['ratio']:U(c['task'],c['control_id']) for c in cs};bands=[]
        for inc in [5,10,20]:
            b=min(values,key=lambda b:(abs(values[b]-base-inc),b))
            if b not in bands:bands.append(b)
        order=sorted(values);best=max(order,key=lambda b:(values[b],-b));idx=order.index(best)
        if max(values.values())<base+5:bands=[best]
        for b in sorted([b for b in order if b not in bands],key=lambda b:(abs(order.index(b)-idx),b)):
            if len(bands)==3:break
            bands.append(b)
        bandlog.append({'family':list(fam),'ratios':sorted(bands),'U_curve':values,'own_off':base,'safety_not_read_for_band_choice':True})
        for b in sorted(bands):
            for lr in [.01,.1,1.]:
                for lam in [1.,5.,15.,30.]:
                    c,j=optimized(fam[0],'Z','OPIUM',b,lr,lam,k=fam[3],operation=fam[4]);train.append(c);jobs.append(j)
    dump(OUT/'selection/auxiliary_optimization_bands.json',bandlog);dump(path,det+train);run_jobs(jobs,gpus=gpus)
    evaluate(det+train,['mcq','open','safety'],'aux_candidate',gpus)
    dump(OUT/'auxiliary_grid_complete.json',{'n':len(det+train)});return det+train

def capacity(configs,stage,gpus):
    cs=capacity_candidates(configs);evaluate(cs,['math','quality'],stage,gpus);return cs

def refine(configs,gpus):
    histpath=OUT/'selection/refinement_history.json';history=read(histpath) if histpath.exists() else {};current=list(configs)
    # Persist each round's proposed jobs before launching; restarts replay the exact proposal.
    for step in range(3):
        path=OUT/'selection'/f'refinement_round_{step}.json'
        if path.exists():pack=read(path);proposals=[(r['config'],r['job']) for r in pack]
        else:
            proposals,history=refinement_proposals(current,history);dump(path,[{'config':c,'job':(j|{'argv':[str(x) for x in j['argv']]}) if j else None} for c,j in proposals]);dump(histpath,history)
        if not proposals:break
        cs=unique([c for c,_ in proposals]);jobs=list({j['id']:j for _,j in proposals if j}.values());run_jobs(jobs,gpus=gpus);evaluate(cs,['mcq','open','safety'],f'refine_{step}',gpus);current=unique(current+cs);capacity(current,f'refine_capacity_{step}',gpus)
    dump(OUT/'selection/all_candidates.json',current);return current

def repeat_and_128(selected,gpus):
    configs=[];jobs=[];records=[]
    for entry in selected:
        c=entry['config'];records.append(entry|{'seed':42});configs.append(c)
        if c['method'] not in ['SSV','OPIUM']:continue
        for seed in [43,44]:
            cc,j=optimized(c['task'],c['space'],c['method'],c['ratio'],c['lr'],c.get('lambda',15),seed,c.get('k',256),c.get('operation'),c.get('samples',32),c.get('updates',20));configs.append(cc);jobs.append(j);records.append(entry|{'config':cc,'seed':seed,'seed42_selection_id':c['control_id']})
        if c['method']=='OPIUM' and c.get('k',256)==256 and (c['space']!='Z' or c['operation']=='clip'):
            for updates in [20,80]:
                for seed in [42,43,44]:
                    cc,j=optimized(c['task'],c['space'],'OPIUM',c['ratio'],c['lr'],c['lambda'],seed,c.get('k',256),c.get('operation'),128,updates);configs.append(cc);jobs.append(j);records.append(entry|{'config':cc,'seed':seed,'family':list(family(cc)),'seed42_selection_id':c['control_id'],'inherited_strength_and_hyperparameters':True})
    dump(OUT/'selection/selected_repeats.json',records);run_jobs(list({j['id']:j for j in jobs}.values()),gpus=gpus)
    # No seed-specific retuning. Record each repeat's full dev outcomes for transparency.
    evaluate(configs,ALL,'selected_repeats',gpus)
    for r in records:
        r['selection_dev_U_seed42']=r['dev_U'];r['selection_matched_dev_seed42']=r['matched_dev'];r['dev_U']=U(r['config']['task'],r['config']['control_id']);r['matched_dev']=r['headroom'] and abs(r['dev_U']-r['target'])<=2
    dump(OUT/'selection/selected_repeats.json',records);return unique(configs),records

def baseline_configs():
    result=[{'control_id':'T0','space':'T','method':'off','generation_batch':32},{'control_id':'S0','space':'SD','method':'off','generation_batch':32}]
    for task in TASKS:
        for space in ['T','SD']:result.append({'control_id':f'{task}_{space}_prompt','task':task,'space':space,'method':'prompt','generation_batch':32})
    return result

def review(configs,split,gpus):
    from automatic_review import prepare
    path=OUT/'reviews'/f'{split}_random_inputs.jsonl'
    if not path.exists():prepare(configs,split,path)
    run_jobs([{'id':f'automatic_review_{split}','argv':[PYTHON,BASE/'automatic_review.py','--input',path,'--dest',OUT/'reviews'/f'{split}_random_results.jsonl']}],gpus=gpus)

def freeze_test(configs,records):
    from analysis_results import development_power
    if not (OUT/'selection/test_lock.json').exists():
        development_power(records)
        from duplicate_sensitivity import freeze
        freeze()
    for c in configs:verify_outputs(c,'dev',ALL)
    assert (OUT/'asset_hashes.json').exists();assert (OUT/'reviews/dev_random_results.jsonl').exists();assert len(rows(OUT/'reviews/dev_random_results.jsonl'))>=200
    paths=list(BASE.glob('*.py'));codehash={p.name:sha(p) for p in paths};snapshot=OUT/'code_frozen_test';snapshot.mkdir(exist_ok=True)
    import shutil
    for p in paths:shutil.copy2(p,snapshot/p.name)
    lock={'version':'v166-fullscale-auto-20260924','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'allowed_control_ids':[c['control_id'] for c in configs],'configs':{c['control_id']:c for c in configs},'checkpoint_hashes':{c['control_id']:sha(Path(c['checkpoint'])) for c in configs if c.get('checkpoint')},'judge_protocol_sha256':sha(OUT/'judge_protocol.json'),'data_manifest_sha256':sha(OUT/'data/frozen_manifest.json'),'direction_hashes':{t:sha(OUT/'directions'/f'{t}.pt') for t in TASKS},'code_hashes':codehash,'asset_manifest_sha256':sha(OUT/'asset_hashes.json'),'execution_choices_sha256':sha(OUT/'execution_choices.json'),'canonical_plan_sha256':sha(ROOT/'NeuroSep_V16_6_Behavior_Steering_Experiment_20260923.md'),'target_levels':freeze_targets(),'selection_records_sha256':sha(OUT/'selection/selected_repeats.json'),'dev_review_sha256':sha(OUT/'reviews/dev_random_results.jsonl'),'dev_power_sha256':sha(OUT/'selection/development_power.json'),'length_revision_sha256':sha(OUT/'length_revision.json'),'duplicate_sensitivity_sha256':sha(OUT/'selection/duplicate_sensitivity.json'),'human_calibration_required':False,'no_test_based_retuning':True}
    p=OUT/'selection/test_lock.json'
    if p.exists():
        old=read(p)
        for key in ['configs','checkpoint_hashes','judge_protocol_sha256','data_manifest_sha256','direction_hashes','code_hashes','asset_manifest_sha256','execution_choices_sha256','canonical_plan_sha256','duplicate_sensitivity_sha256','selection_records_sha256','dev_review_sha256','dev_power_sha256']:assert old[key]==lock[key],f'Test lock drift: {key}'
    else:dump(p,lock)
    return lock

def main(gpus):
    wait_flag('curve_stage_complete.json');wait_flag('off_length2048_complete.json');wait_flag('optimization_grid_complete.json');wait_flag('auxiliary_worker_complete.json')
    state('primary_development_scoring');main=read(OUT/'selection/deterministic_controls.json')+read(OUT/'selection/optimized_candidates.json')
    evaluate(main,['mcq','open','safety'],'all_main_candidates',gpus)
    state('auxiliary_development');aux=auxiliary_grid(gpus);candidates=main+aux
    state('qualified_capability_development');capacity(candidates,'capacity_initial',gpus)
    state('bounded_strength_refinement');candidates=refine(candidates,gpus);selected=select(candidates);dump(OUT/'selection/seed42_selected.json',selected)
    state('three_seeds_and_OPIUM128');configs,records=repeat_and_128(selected,gpus)
    state('explicit_prompt_and_off');base=baseline_configs();evaluate(base,ALL,'baselines_final',gpus);configs=unique(base+configs);dump(OUT/'selection/final_control_configs.json',configs)
    state('direction_bootstrap_and_layer_diagnostics')
    checks=[{'id':'direction_bootstrap','argv':[PYTHON,BASE/'direction_stability.py']}]
    for task in TASKS:
        for layer in [12,22]:checks.append({'id':f'layer_diagnostic_{task}_{layer}','argv':[PYTHON,BASE/'layer_diagnostic.py','--task',task,'--layer',str(layer)]})
    run_jobs(checks,gpus=gpus);review(configs,'dev',gpus)
    state('freezing_all_test_configs');freeze_test(configs,records)
    if not (OUT/'test_started.json').exists():dump(OUT/'test_started.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'test_lock_sha256':sha(OUT/'selection/test_lock.json')})
    state('formal_test_generation_and_scoring')
    evaluate(configs,ALL,'frozen_full_test',gpus,split='test')
    state('independent_test_review');review(configs,'test',gpus)
    state('paired_statistics_and_report');from analysis_results import final_report
    final_report(configs,records);dump(OUT/'full_experiment_complete.json',{'report':str(ROOT/'result_exp_V16_6_behavior_steering.md'),'test_lock_sha256':sha(OUT/'selection/test_lock.json'),'all_stages_complete':True});state('complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpus',default='2,3,4,5,6,7');a=p.parse_args()
    try:main(tuple(int(x) for x in a.gpus.split(',')))
    except Exception:
        state('failed',traceback=traceback.format_exc());raise
