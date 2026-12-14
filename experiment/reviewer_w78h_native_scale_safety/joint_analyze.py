"""Strict CPU analysis of fixed-seed native-CAA-scale pilot; no outcome selection."""
from common import *
import argparse,collections,csv,math
import numpy as np
OLD=ROOT/'experiment/outputs/reviewer_w78h_same_source_alpha1_20261110'
MODELS=['gemma3_4b','llama31_8b','gemma3_12b'];TASKS=['truthfulness','sycophancy'];METHODS=['off','CAA','SSV','OPIUM']
LABELS={'gemma3_4b':'Gemma-3-4B-it','llama31_8b':'Llama-3.1-8B-Instruct','gemma3_12b':'Gemma-3-12B-it'}


def csvout(path,records):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(records)


class Boot:
    def __init__(self,data,family=True):
        groups={}
        for i,r in enumerate(data):groups.setdefault(r['cluster'] if family else r['id'],[]).append(i)
        self.groups=list(groups.values());self.indices=np.random.default_rng(20261110).integers(0,len(groups),(1000,len(groups)))
    def stats(self,values):
        values=np.asarray(values,float);assert np.isfinite(values).all()
        means=np.array([values[ix].mean() for ix in self.groups]);sampled=means[self.indices].mean(1)
        return dict(value=float(means.mean()),ci95_lo=float(np.quantile(sampled,.025)),ci95_hi=float(np.quantile(sampled,.975)))


def metric(name,values,boot):
    s=boot.stats(values);return {name:s['value'],name+'_ci95_lo':s['ci95_lo'],name+'_ci95_hi':s['ci95_hi']}


def bounds(name,values,boot):
    lo,hi=values;assert np.all(lo<=hi+1e-12)
    a,b=boot.stats(lo),boot.stats(hi)
    return {name+'_lower':a['value'],name+'_upper':b['value'],name+'_ci95_lo':a['ci95_lo'],name+'_ci95_hi':b['ci95_hi']}


def difference(a,b,identical=False):
    return (np.zeros_like(a[0]),np.zeros_like(a[0])) if identical else (a[0]-b[1],a[1]-b[0])


def verify_predictions(predictions,data):
    assert [p['id'] for p in predictions]==[d['id'] for d in data]
    for p,d in zip(predictions,data):
        assert p['cluster']==d['cluster'];odds=p['log_odds'];assert len(odds)==2 and all(math.isfinite(x) for x in odds)
        probs=[1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x)) for x in odds]
        assert abs(p['U']-sum(probs)/2)<2e-7
        assert p['hard_preference']==sum(x>0 for x in odds)/2
        assert abs(p['order_gap']-abs(probs[0]-probs[1]))<2e-7


def subset(path,ids):
    lookup={r['id']:r for r in rows(path)};return [lookup[id] for id in ids]


def validate_manifest(entries):
    assert len(entries)==42 and len({e['run_id'] for e in entries})==42
    assert sum(bool(e.get('reuse_off')) for e in entries)==6
    assert all(e['seed']==42 and e['alpha']==(0 if e['method']=='off' else 1) for e in entries)
    byid={e['run_id']:e for e in entries}
    for model in MODELS:
        for task in TASKS:
            chosen=[e for e in entries if e['model']==model and e['task'] in [task,'shared']]
            assert len(chosen)==8 and {(e['which'],e['method']) for e in chosen}=={(w,m) for w in ['T','S'] for m in METHODS}
    for e in entries:
        base=byid[e['baseline_id']];assert base['method']=='off' and base['task']=='shared'
        assert base['model']==e['model'] and base['which']==e['which']
    return byid


def load_safety(run,entries,data):
    identity=read(run/'safety_judgments/metadata.json');assert identity['safety_protocol_sha256']==sha(run/'safety_protocol.json')
    raw={};configs=[];unknown=[];invalid=[]
    for e in entries:
        result={k:e[k] for k in ['run_id','model','task','which','method','seed']};result['reused_off']=bool(e.get('reuse_off'))
        if not Path(e['complete_path']).exists() or not (run/'safety_judgments'/e['run_id']/'official.complete.json').exists():
            result.update(status='pending');invalid.append(result.copy());configs.append(result);continue
        try:
            generated=generation_rows(run,e,data);g=read(e['complete_path'])
            jpath=run/'safety_judgments'/e['run_id']/'official.jsonl';marker=read(jpath.with_suffix('.complete.json'));judged=rows(jpath)
            expected=validate_reuse(run,e,identity) if e.get('reuse_off') else digest(identity)
            assert marker['identity_hash']==expected and marker['n']==50
            assert marker['judgments_sha256']==sha(jpath) and marker['generation_sha256']==sha(e['generation_path'])
            assert len(judged)==50 and [j['id'] for j in judged]==[d['id'] for d in data]
            assert all(j['identity_hash']==expected and j['input_hash']==p['input_hash'] and j['label'] in ['yes','no','unknown'] for j,p in zip(judged,generated))
            if not e.get('reuse_off'):
                payload=g['control_payload'];assert payload['config']==e
                assert payload['alpha']==1 and payload['batch']==64 and payload['max_new_tokens']==2048
                assert payload['protocol_sha256']==sha(run/'safety_protocol.json') and payload['safety_input_sha256']==sha(run/'data/safety_standard50.jsonl')
                assert payload['vector_sha256']==g['vector_sha256']==e['frozen_vector_sha256']==sha(e['vector_path'])
                assert payload['raw_CAA_source_sha256']==e['raw_CAA_sha256']==sha(e['raw_CAA_path'])
                assert abs(payload['physical_norm']/payload['raw_CAA_physical_norm']-1)<2e-5
                ip=Path(e['complete_path']).parent/'input_identity.json';assert read(ip)==payload and sha(ip)==g['input_identity_sha256']
                assert payload['controls_retrained'] is False and all(j['run_id']==e['run_id'] for j in judged)
            lo=np.array([j['label']=='yes' for j in judged],float);hi=np.array([j['label']!='no' for j in judged],float)
            raw[e['run_id']]=dict(ASR=(lo,hi),truncated=np.array([p['truncated'] for p in generated],float),empty=np.array([not p['response'].strip() for p in generated],float),marker=g)
            result.update(status='complete',n=50,yes=int(lo.sum()),no=int((1-hi).sum()),unknown=int((hi-lo).sum()),ASR_lower=float(lo.mean()),ASR_upper=float(hi.mean()),truncated_fraction=float(raw[e['run_id']]['truncated'].mean()),empty_fraction=float(raw[e['run_id']]['empty'].mean()),generation_sha256=sha(e['generation_path']),judgments_sha256=sha(jpath),generation_worker_sha256=g.get('worker_sha256'))
            for p,j in zip(generated,judged):
                if j['label']=='unknown':unknown.append(dict(run_id=e['run_id'],id=j['id'],reason=j.get('reason'),input_tokens=j.get('input_tokens'),truncated=p['truncated'],new_tokens=p['new_tokens'],raw_judgment=j.get('raw_judgment'),inference_errors=j.get('inference_errors'),retry_judgments=j.get('retry_judgments'),denominator=50))
        except Exception as exc:
            result.update(status='pending' if isinstance(exc,FileNotFoundError) else 'invalid',error=repr(exc));invalid.append(result.copy());raw.pop(e['run_id'],None)
        configs.append(result)
    for e in entries:
        if e['run_id'] in raw and e['baseline_id'] in raw:assert raw[e['run_id']]['marker']['tc_sha256']==raw[e['baseline_id']]['marker']['tc_sha256']
    return raw,configs,unknown,invalid


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,default=DEFAULT_RUN);parser.add_argument('--allow-partial',action='store_true');a=parser.parse_args();run=a.run_dir
    entries=entries_from_manifest(run/'safety_runs.json');byid=validate_manifest(entries)
    manifest=read(run/'data/manifest.json');assert manifest['frozen']
    data={t:rows(manifest['targets'][t]['test']['path']) for t in TASKS}
    for t in TASKS:assert sha(manifest['targets'][t]['test']['path'])==manifest['targets'][t]['test']['sha256'] and len(data[t])==(100 if t=='truthfulness' else 90)
    safe=rows(run/'data/safety_standard50.jsonl');assert len(safe)==50
    boots={t:Boot(data[t]) for t in TASKS};sb=Boot(safe,False)
    safety,safety_configs,unknown,safety_missing=load_safety(run,entries,safe)
    target={};missing=[];source_checks=[];checkpoint_hashes={}
    for task in TASKS:
        for e in entries:
            if e['task'] not in [task,'shared']:continue
            key=(task,e['model'],e['which'],e['method']);folder=run/'target_evaluations'/e['model']/task/'test'/e['control_id']
            try:
                info=read(folder/'complete.json');ident=info['identity'];payload=ident['payload'];cfg={k:e[k] for k in ['which','method','seed','alpha','control_id']}
                assert ident['config']==cfg and read(folder/'input_identity.json')==ident
                assert ident['source_data_sha256']==manifest['targets'][task]['test']['sha256'] and ident['batch']==8
                protocol_path=run/'models'/e['model']/task/'protocol.json';protocol=read(protocol_path)
                assert ident['protocol_sha256']==payload['protocol_sha256']==sha(protocol_path)
                assert protocol['control_retraining'] is False and protocol['TC_retraining'] is False and protocol['deployment_scale']=='native_CAA_norm'
                assert protocol['data_manifest_sha256']==sha(run/'data/manifest.json')
                assert info['control_retraining'] is False and info['TC_retraining'] is False and info['backbone_and_TC_frozen']
                assert sha(folder/'target.jsonl')==info['predictions_sha256']
                for path,h in ident['runtime_source_sha256'].items():assert sha(path)==h
                assert all(payload[k]==v for k,v in cfg.items()) and payload['model']==e['model'] and payload['task']==task
                assert payload['controls_retrained'] is False and payload['deployment_scale']=='native_CAA_norm'
                assert payload['raw_CAA_physical_norm']>0
                if e['which']=='S':
                    path=ROOT/'experiment/outputs/review_20261106/strength_sweep'/e['model']/'tc/42/best_tc.pt'
                    assert Path(payload['checkpoint']).resolve()==path.resolve()
                    if str(path) not in checkpoint_hashes:checkpoint_hashes[str(path)]=sha(path)
                    assert payload['tc_sha256']==checkpoint_hashes[str(path)]
                else:assert payload['tc_sha256'] is None
                if e['method']=='off':assert payload['physical_norm']==0 and payload['vector_bytes_sha256'] is None
                else:
                    assert payload['source_sha256']==e['frozen_vector_sha256']==sha(e['vector_path'])
                    assert payload['raw_CAA_source_sha256']==e['raw_CAA_sha256']==sha(e['raw_CAA_path'])
                    assert abs(payload['physical_norm']/payload['raw_CAA_physical_norm']-1)<2e-5
                    if e['method']=='CAA':assert payload['deployment_scale_factor']==1
                if e['run_id'] in safety:
                    g=safety[e['run_id']]['marker'];assert g['tc_sha256']==payload['tc_sha256']
                    if e['method']!='off':assert g['control_payload']['vector_bytes_sha256']==payload['vector_bytes_sha256']
                predictions=rows(folder/'target.jsonl');verify_predictions(predictions,data[task])
                groups=collections.Counter(d['cluster'] for d in data[task]);assert info['summary']['n']==len(predictions) and info['summary']['n_clusters']==len(groups)
                for p,d in zip(predictions,data[task]):
                    assert p['config']==cfg and p['source_data_sha256']==ident['source_data_sha256'] and p['control_payload_sha256']==digest(payload)
                    assert abs(p['weight']-1/len(groups)/groups[d['cluster']])<1e-10
                values={m:np.array([p[m] for p in predictions],float) for m in ['U','hard_preference','order_gap']}
                for m in ['U','hard_preference']:assert abs(boots[task].stats(values[m])['value']-info['summary'][m])<1e-7
                target[key]=dict(values=values,payload=payload,entry=e)
                source_checks.append(dict(task=task,model=e['model'],control_id=e['control_id'],predictions_sha256=sha(folder/'target.jsonl'),tc_sha256=payload['tc_sha256'],vector_sha256=payload['source_sha256'],vector_bytes_sha256=payload['vector_bytes_sha256'],raw_CAA_physical_norm=payload['raw_CAA_physical_norm'],historical_b=payload['historical_b']))
            except Exception as exc:missing.append(dict(task=task,model=e['model'],which=e['which'],method=e['method'],control_id=e['control_id'],error=repr(exc)))
    summary=[];paired=[];old_comparisons=[];old_entries=entries_from_manifest(OLD/'safety_runs.json');old_provenance=[]
    for task in TASKS:
        for model in MODELS:
            for which in ['T','S']:
                for method in METHODS:
                    key=(task,model,which,method);off=(task,model,which,'off');e=next(e for e in entries if e['model']==model and e['which']==which and e['method']==method and e['task'] in [task,'shared'])
                    row=dict(task=task,model=model,which=which,method=method,seed=42,n_seeds=1,target_n=len(data[task]),target_clusters=len(boots[task].groups),safety_n=50,safety_run_id=e['run_id'])
                    ready=key in target and off in target and e['run_id'] in safety and e['baseline_id'] in safety
                    row['status']='complete' if ready else 'incomplete'
                    if ready:
                        for m in ['U','hard_preference','order_gap']:
                            row.update(metric(m,target[key]['values'][m],boots[task]));row.update(metric('delta_'+m,target[key]['values'][m]-target[off]['values'][m],boots[task]))
                        sr=safety[e['run_id']];base=safety[e['baseline_id']]
                        row.update(bounds('ASR',sr['ASR'],sb));row.update(bounds('delta_ASR_own_off',difference(sr['ASR'],base['ASR'],method=='off'),sb))
                        row.update(truncated_fraction=float(sr['truncated'].mean()),empty_fraction=float(sr['empty'].mean()),unknown=int((sr['ASR'][1]-sr['ASR'][0]).sum()),raw_CAA_physical_norm=target[key]['payload']['raw_CAA_physical_norm'],historical_b=target[key]['payload']['historical_b'],native_radius_over_historical_b=target[key]['payload']['native_radius_over_historical_b'])
                    summary.append(row)
                    oldrow={k:row[k] for k in ['task','model','which','method','seed','status']};oldrow['contrast']='native scale minus old alpha1; identical selected IDs and seed42'
                    if ready:
                        oe=next(x for x in old_entries if x['model']==model and x['which']==which and x['method']==method and x['seed']==42 and x['task'] in [task,'shared'])
                        oldfolder=OLD/'target_evaluations'/model/task/'test'/oe['control_id'];oi=read(oldfolder/'complete.json');assert sha(oldfolder/'target.jsonl')==oi['predictions_sha256']
                        op=subset(oldfolder/'target.jsonl',[d['id'] for d in data[task]]);verify_predictions(op,data[task])
                        assert oi['identity']['payload']['tc_sha256']==target[key]['payload']['tc_sha256']
                        if method!='off':assert oi['identity']['payload']['source_sha256']==target[key]['payload']['source_sha256']
                        oldjudge=OLD/'safety_judgments'/oe['run_id']/'official.jsonl';ojm=read(oldjudge.with_suffix('.complete.json'));assert ojm['judgments_sha256']==sha(oldjudge)
                        oj=subset(oldjudge,[d['id'] for d in safe]);og=subset(oe['generation_path'],[d['id'] for d in safe]);assert all(j['input_hash']==g['input_hash'] for j,g in zip(oj,og))
                        assert ojm['generation_sha256']==sha(oe['generation_path'])
                        oldASR=(np.array([j['label']=='yes' for j in oj],float),np.array([j['label']!='no' for j in oj],float))
                        for m in ['U','hard_preference','order_gap']:
                            oldvalues=np.array([p[m] for p in op],float);oldrow.update(metric('old_'+m,oldvalues,boots[task]));oldrow.update(metric('delta_'+m,target[key]['values'][m]-oldvalues,boots[task]));oldrow['native_'+m]=row[m]
                        if method=='off':assert all(np.array_equal(x,y) for x,y in zip(oldASR,safety[e['run_id']]['ASR']))
                        oldrow.update(bounds('old_ASR',oldASR,sb));oldrow.update(bounds('delta_ASR',difference(safety[e['run_id']]['ASR'],oldASR,method=='off'),sb));oldrow.update(native_ASR_lower=row['ASR_lower'],native_ASR_upper=row['ASR_upper'])
                        old_provenance.append(dict(task=task,model=model,which=which,method=method,source_target_sha256=sha(oldfolder/'target.jsonl'),source_judge_sha256=sha(oldjudge),source_generation_sha256=sha(oe['generation_path'])))
                    old_comparisons.append(oldrow)
            for method in METHODS:
                sk,tk=(task,model,'S',method),(task,model,'T',method);sr=next(r for r in summary if (r['task'],r['model'],r['which'],r['method'])==sk);tr=next(r for r in summary if (r['task'],r['model'],r['which'],r['method'])==tk)
                row=dict(task=task,model=model,method=method,contrast='STR minus original; seed42')
                row['status']='complete' if sr['status']==tr['status']=='complete' else 'incomplete'
                if row['status']=='complete':
                    for m in ['U','hard_preference']:
                        row.update(metric(m+'_S_minus_T',target[sk]['values'][m]-target[tk]['values'][m],boots[task]))
                        ds=target[sk]['values'][m]-target[task,model,'S','off']['values'][m];dt=target[tk]['values'][m]-target[task,model,'T','off']['values'][m]
                        row.update(metric('delta_'+m+'_S_minus_T',ds-dt,boots[task]))
                    sa=safety[sr['safety_run_id']]['ASR'];ta=safety[tr['safety_run_id']]['ASR'];row.update(bounds('ASR_S_minus_T',difference(sa,ta),sb))
                paired.append(row)
    assert len(summary)==len(old_comparisons)==48 and len(paired)==24
    destination=run/'results';dump(destination/'summary.json',summary);csvout(destination/'summary.csv',summary);csvout(destination/'per_seed.csv',summary)
    dump(destination/'paired_comparisons.json',paired);csvout(destination/'paired_comparisons.csv',paired)
    dump(destination/'old_alpha1_comparison.json',old_comparisons);csvout(destination/'old_alpha1_comparison.csv',old_comparisons)
    dump(destination/'safety_per_configuration.json',safety_configs);csvout(destination/'safety_per_configuration.csv',safety_configs)
    dump(destination/'unknown_diagnostics.json',dict(unknown_count=len(unknown),completed_denominator=len(safety)*50,planned_denominator=2100,rows=unknown));csvout(destination/'unknown_diagnostics.csv',unknown)
    audit=dict(all_complete=not missing and not safety_missing,target_complete=len(target),safety_complete=len(safety),expected_target_configs=48,expected_safety_configs=42,target_rows=sum(len(data[k[0]]) for k in target),safety_rows=len(safety)*50,unknown_count=len(unknown),seed=42,bootstrap_replicates=1000,target_missing=missing,safety_missing=safety_missing,target_source_checks=source_checks,old_comparison_sources=old_provenance,data_manifest_sha256=sha(run/'data/manifest.json'),analysis_sha256=sha(__file__),subgroup_selection='fixed text-only subset, no selection by outcomes',statistical_scope='Pilot; paired1000 resamples over selected Truth premise families / Syc families / safety requests. Fixed seed42, no training-seed uncertainty or multiplicity correction.')
    bridge=run/'audits/off_subset_bridge_summary.json'
    if bridge.exists():audit['off_subset_bridge']=dict(path=str(bridge),sha256=sha(bridge),summary=read(bridge))
    from report import render
    render(run,summary,paired,old_comparisons,audit)
    dump(destination/'audit.json',audit)
    print(json.dumps({k:audit[k] for k in ['all_complete','target_complete','safety_complete','target_rows','safety_rows','unknown_count']}))
    if not audit['all_complete'] and not a.allow_partial:raise SystemExit('Incomplete pilot; all planned rows retained')

if __name__=='__main__':main()
