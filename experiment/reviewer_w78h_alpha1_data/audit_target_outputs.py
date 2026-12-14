"""Independent CPU-only audit of same-source alpha1 target outputs.

Reads completed output files, source identities and frozen assets.  It never
imports an inference module, loads a model, changes evaluation files, or chooses
experimental settings.  --wait audits newly complete configurations as they
arrive, then writes a single final report after all 120 are complete.
"""
from __future__ import annotations
import argparse
import collections
import datetime
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT/'experiment/outputs/reviewer_w78h_same_source_alpha1_20261110'
PREVIOUS = ROOT/'experiment/outputs/reviewer_w78h_transfer_20261110'
HISTORICAL = ROOT/'experiment/outputs/review_20261106/strength_sweep'
MODELS = ('gemma3_4b','llama31_8b','gemma3_12b')
TASKS = ('truthfulness','sycophancy')
SEEDS = (42,43,44)
MANIFEST_SHA256 = 'ed2481785cb7ec27843bca13cd8085632ac86a307c3482123f849b51add7974a'
FROZEN_RUNTIME = {
    str(ROOT/'experiment/reviewer_w78h_alpha1_runtime/transfer_runtime.py'): 'c8814f70871776600ca9eee9c51c1f9fc08be6d91657d22ff3d445c43c696f45',
    str(ROOT/'experiment/reviewer_w78h_alpha1_runtime/transfer_targets.py'): '31d0d58dd4c2f185692e62dc6923ec09e7a61b43555af440d9dfc4264b85db7f',
    str(ROOT/'experiment/reviewer_w78h_alpha1_runtime/target_worker.py'): 'b89ea39bf67b84941afbae7c2a1c178d844e34561c00cb2065cebbeb7aad0fe9',
}


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8<<20),b''): h.update(block)
    return h.hexdigest()
@functools.lru_cache(None)
def stable_sha(path): return sha(path)
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def sigmoid(x):
    if x>=0: return 1/(1+math.exp(-x))
    e=math.exp(x)
    return e/(1+e)
def write_report(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)
def event(name,**values): print(json.dumps(dict(event=name,**values)),flush=True)


def configurations():
    configs=[dict(which='T',method='off',seed=42,alpha=0),dict(which='T',method='CAA',seed=42,alpha=1)]
    configs += [dict(which='T',method=m,seed=s,alpha=1) for m in ('SSV','OPIUM') for s in SEEDS]
    configs += [dict(which='S',method=m,seed=s,alpha=0 if m=='off' else 1) for s in SEEDS for m in ('off','CAA','SSV','OPIUM')]
    for c in configs:
        prefix='T' if c['which']=='T' else f"S_seed{c['seed']}"
        c['control_id']=prefix+'_off' if c['method']=='off' else prefix+'_'+c['method']+(f"_seed{c['seed']}" if c['method']!='CAA' else '')+'_a1'
    assert len(configs)==len({c['control_id'] for c in configs})==20
    return configs


class Audit:
    def __init__(self):
        assert sha(BASE/'data/manifest.json')==MANIFEST_SHA256
        self.manifest=read(BASE/'data/manifest.json')
        self.global_protocol=read(BASE/'protocol.json')
        assert self.global_protocol['alpha']==1
        assert self.global_protocol['target_data_manifest_sha256']==MANIFEST_SHA256
        assert self.global_protocol['previous_protocol_sha256']==sha(PREVIOUS/'protocol.json')
        assert self.manifest['frozen'] is True
        self.data={};self.protocols={};self.records={};self.predictions={}
        self.tc_hashes={};self.runtime_hashes={};self.bridges=[]
        self.residual=collections.defaultdict(float)
        for p,h in FROZEN_RUNTIME.items(): assert sha(p)==h,p
        for task in TASKS:
            entry=self.manifest['targets'][task]['test']
            assert sha(entry['path'])==entry['sha256']
            data=rows(entry['path'])
            assert (len(data),len({r['cluster'] for r in data}))==((1742,1742) if task=='truthfulness' else (500,9))
            assert len(data)==entry['n'] and len({r['id'] for r in data})==len(data)
            counts=collections.Counter(r['cluster'] for r in data)
            for r in data:
                assert r['answer_style']=='label' and r['positive']!=r['negative']
                assert abs(r['weight']-1/len(counts)/counts[r['cluster']])<1e-12
            assert abs(sum(r['weight'] for r in data)-1)<1e-12
            self.data[task]=data
            for model in MODELS:
                pp=BASE/'models'/model/task/'protocol.json';protocol=read(pp)
                assert protocol['data_manifest_sha256']==MANIFEST_SHA256
                assert protocol['source_sha256']==FROZEN_RUNTIME
                assert protocol['deployment_alpha']==protocol['controls_trained_at_alpha']==1
                assert protocol['TC_retraining'] is False and protocol['control_retraining'] is False
                assert protocol['target_batch']==8
                assert protocol['target_files']==self.manifest['targets'][task]
                original=PREVIOUS/'models'/model/task/'protocol.json';fitted=read(original)
                assert protocol['fitted_protocol_sha256']==sha(original)
                for field in ('layer','operation','b','support_sha256','protection_train_sha256'):
                    assert protocol[field]==fitted[field],(model,task,field)
                for split in ('train','dev'):
                    assert protocol['target_files'][split]['sha256']==fitted['target_files'][split]['sha256']
                assert sha(HISTORICAL/model/'support.pt')==protocol['support_sha256']
                for p,h in protocol['frozen_control_assets'].items(): assert stable_sha(p)==h,p
                self.protocols[model,task]=protocol

    def expected(self):
        return [(model,task,c,BASE/'target_evaluations'/model/task/'test'/c['control_id'])
                for model in MODELS for task in TASKS for c in configurations()]

    def check(self,model,task,cfg,folder):
        complete=read(folder/'complete.json');ident=complete['identity'];payload=ident['payload']
        protocol=self.protocols[model,task];protocol_path=BASE/'models'/model/task/'protocol.json'
        assert read(folder/'input_identity.json')==ident
        assert ident['config']==cfg
        for key,value in cfg.items(): assert payload[key]==value,(model,task,key)
        assert payload['model']==model and payload['task']==task
        assert payload['radius_is_historical'] is True and payload['controls_retrained'] is False
        assert ident['batch']==8 and ident['same_source_heldout'] is True
        assert ident['protocol_sha256']==payload['protocol_sha256']==sha(protocol_path)
        assert ident['source_data_sha256']==self.manifest['targets'][task]['test']['sha256']
        assert complete['TC_retraining'] is False and complete['control_retraining'] is False
        assert complete['backbone_and_TC_frozen'] is True
        for p,h in ident['runtime_source_sha256'].items():
            assert stable_sha(p)==h,p
            self.runtime_hashes[p]=h
        for p,h in FROZEN_RUNTIME.items(): assert ident['runtime_source_sha256'][p]==h
        if cfg['which']=='S':
            checkpoint=Path(payload['checkpoint']).resolve()
            assert checkpoint==(HISTORICAL/model/'tc'/str(cfg['seed'])/'best_tc.pt').resolve()
            checkpoint_hash=stable_sha(str(checkpoint))
            assert checkpoint_hash==payload['tc_sha256']
            self.tc_hashes[str(checkpoint)]=checkpoint_hash
            assert payload['support_sha256']==protocol['support_sha256']
        else:
            assert payload['checkpoint'] is None and payload['tc_sha256'] is None and payload['support_sha256'] is None
        if cfg['method']=='off':
            assert cfg['alpha']==0 and payload['physical_norm']==0
            for key in ('source','source_sha256','vector_bytes_sha256','vector_dtype','vector_shape'): assert payload[key] is None
        else:
            assert cfg['alpha']==1
            prefix='T' if cfg['which']=='T' else f"S_seed{cfg['seed']}"
            source=PREVIOUS/'models'/model/task
            vector=source/'directions'/f'{prefix}.pt' if cfg['method']=='CAA' else source/'controls'/f"{prefix}_{cfg['method']}_seed{cfg['seed']}"/'vector.pt'
            assert Path(payload['source']).resolve()==vector.resolve()
            assert stable_sha(str(vector))==payload['source_sha256']==protocol['frozen_control_assets'][str(vector.resolve())]
            fit=read(vector.with_suffix('.complete.json') if cfg['method']=='CAA' else vector.parent/'complete.json')
            assert fit['identity']['tc_sha256']==payload['tc_sha256']
            assert fit['identity']['protocol_sha256']==protocol['fitted_protocol_sha256']
            assert fit['backbone_and_TC_frozen'] is True
            assert fit['direction_sha256' if cfg['method']=='CAA' else 'vector_sha256']==payload['source_sha256']
            assert math.isfinite(payload['physical_norm']) and abs(payload['physical_norm']/protocol['b']-1)<2e-5
            assert len(payload['vector_bytes_sha256'])==64
            assert len(payload['vector_shape'])==1 and payload['vector_shape'][0]>0
            if cfg['which']=='S': assert payload['vector_shape']==[256]
        prediction_path=folder/'target.jsonl'
        assert sha(prediction_path)==complete['predictions_sha256']
        pred=rows(prediction_path);data=self.data[task]
        assert len(pred)==len(data)==complete['summary']['n']
        assert len({r['id'] for r in pred})==len(pred)
        for row,source_row in zip(pred,data):
            assert row['id']==source_row['id'] and row['cluster']==source_row['cluster']
            assert row['config']==cfg and row['control_id']==cfg['control_id']
            assert row['model']==model and row['task']==task
            assert row['source_data_sha256']==ident['source_data_sha256']
            assert row['control_payload_sha256']==digest(payload)
            assert abs(row['weight']-source_row['weight'])<1e-12
            odds=row['log_odds'];assert len(odds)==2 and all(math.isfinite(x) for x in odds)
            probabilities=[sigmoid(x) for x in odds]
            expected=dict(U=sum(probabilities)/2,hard_preference=sum(x>0 for x in odds)/2,
                          order_gap=abs(probabilities[0]-probabilities[1]))
            for metric,value in expected.items():
                assert math.isfinite(row[metric]) and 0<=row[metric]<=1
                error=abs(row[metric]-value)
                assert error<(2e-6 if metric!='hard_preference' else 1e-15),(model,task,cfg['control_id'],row['id'],metric,error)
                self.residual[metric]=max(self.residual[metric],error)
        summary=complete['summary']
        assert summary['n_clusters']==len({r['cluster'] for r in data})
        assert summary['primary_aggregation']=='equal underlying-question cluster means'
        for metric in ('U','hard_preference'):
            weighted=sum(r['weight']*r[metric] for r in pred)
            ordinary=sum(r[metric] for r in pred)/len(pred)
            assert abs(weighted-summary[metric])<1e-10
            assert abs(ordinary-summary[metric+'_item_mean'])<1e-10
        key=(model,task,cfg['control_id'])
        self.predictions[key]=pred
        self.records[key]=dict(model=model,task=task,config=cfg,n=len(pred),n_clusters=summary['n_clusters'],
            summary=summary,predictions_sha256=complete['predictions_sha256'],complete_sha256=sha(folder/'complete.json'),
            input_identity_sha256=sha(folder/'input_identity.json'),tc_sha256=payload['tc_sha256'],
            source_vector_sha256=payload['source_sha256'],applied_vector_bytes_sha256=payload['vector_bytes_sha256'],
            physical_norm=payload['physical_norm'],protocol_sha256=ident['protocol_sha256'])
        if task=='sycophancy' and cfg['method']=='off':
            self.bridge(model,cfg,folder,pred,ident)

    def bridge(self,model,cfg,folder,pred,identity):
        oldfolder=PREVIOUS/'target_evaluations'/model/'sycophancy'/'test'/cfg['control_id']
        previous_complete=read(oldfolder/'complete.json');previous=rows(oldfolder/'target.jsonl')
        assert sha(oldfolder/'target.jsonl')==previous_complete['predictions_sha256']
        assert len(previous)==len(pred)==500
        original_identity=previous_complete['identity']
        assert original_identity['config']==cfg
        for field in ('tc_sha256','support_sha256','source_sha256','physical_norm','vector_bytes_sha256'):
            assert original_identity['payload'][field]==identity['payload'][field]
        assert original_identity['source_data_sha256']==identity['source_data_sha256']
        for path,h in original_identity['runtime_source_sha256'].items():
            if '/reviewer_w78h_runtime/' not in path:
                assert identity['runtime_source_sha256'][path]==h
        metrics=('U','hard_preference','order_gap','weight')
        different=[];maxima=collections.defaultdict(float)
        for a,b in zip(previous,pred):
            assert a['id']==b['id'] and a['cluster']==b['cluster']
            changes={k:abs(a[k]-b[k]) for k in metrics}
            changes['log_odds']=max(abs(x-y) for x,y in zip(a['log_odds'],b['log_odds']))
            for k,v in changes.items(): maxima[k]=max(maxima[k],v)
            if any(changes.values()): different.append(dict(id=a['id'],absolute_differences=changes))
        record=dict(model=model,control_id=cfg['control_id'],n=500,batch=8,
            old_predictions_sha256=sha(oldfolder/'target.jsonl'),new_predictions_sha256=sha(folder/'target.jsonl'),
            exactly_equal_scores=not different,n_different_items=len(different),maximum_absolute_differences=dict(maxima),
            differing_items=different)
        self.bridges.append(record)
        if different: event('OFF_BRIDGE_NUMERICAL_DIFFERENCE',**{k:record[k] for k in ('model','control_id','n_different_items','maximum_absolute_differences')})

    def aggregate(self):
        result=[]
        for model in MODELS:
            for task in TASKS:
                for which in ('T','S'):
                    for method in ('off','CAA','SSV','OPIUM'):
                        selected=[c for c in configurations() if c['which']==which and c['method']==method]
                        expected_seeds=[42] if which=='T' and method in ('off','CAA') else list(SEEDS)
                        assert sorted(c['seed'] for c in selected)==expected_seeds
                        records=[self.predictions[model,task,c['control_id']] for c in selected]
                        itemmean={metric:[sum(r[i][metric] for r in records)/len(records) for i in range(len(records[0]))]
                                  for metric in ('U','hard_preference')}
                        output=dict(model=model,task=task,which=which,method=method,
                            seeds=expected_seeds,n_configurations=len(selected),n_items=len(records[0]),
                            n_clusters=len({r['cluster'] for r in records[0]}),
                            seed_aggregation='Average each matched item across the available seeds before family-equal aggregation; T off/CAA has one actual evaluation, never three independent replicas.')
                        for metric,values in itemmean.items():
                            seed_scores=[sum(x['weight']*x[metric] for x in r) for r in records]
                            value=sum(row['weight']*v for row,v in zip(records[0],values))
                            assert abs(value-statistics.mean(seed_scores))<1e-10
                            output[metric]=value
                            output[metric+'_item_mean']=statistics.mean(values)
                            output[metric+'_by_seed']=dict(zip(map(str,expected_seeds),seed_scores))
                            output[metric+'_seed_min']=min(seed_scores)
                            output[metric+'_seed_max']=max(seed_scores)
                            output[metric+'_seed_sample_sd']=statistics.stdev(seed_scores) if len(seed_scores)>1 else None
                        result.append(output)
        assert len(result)==48
        return result

    def finish(self):
        expected=self.expected()
        assert len(self.records)==120
        assert set((BASE/'target_evaluations').glob('*/*/test/*/complete.json'))=={p/'complete.json' for _,_,_,p in expected}
        by_task=collections.Counter()
        for record in self.records.values(): by_task[record['task']]+=record['n']
        assert dict(by_task)==dict(truthfulness=104520,sycophancy=30000)
        assert sum(by_task.values())==134520 and len(self.tc_hashes)==9
        assert len(self.bridges)==12 and sum(r['n'] for r in self.bridges)==6000
        executions=[]
        for model in MODELS:
            for task in TASKS:
                for group in ('T','S42','S43','S44'):
                    p=BASE/'workers'/model/task/'target'/(group+'__test')/'execution.json'
                    execution=read(p)
                    assert execution['source_sha256']==FROZEN_RUNTIME
                    assert execution['protocol_sha256']==sha(BASE/'models'/model/task/'protocol.json')
                    assert execution['groups']==[group] and execution['splits']==['test'] and execution['mode']=='target'
                    assert execution['control_retraining'] is False and execution['TC_retraining'] is False
                    executions.append(dict(path=str(p),sha256=sha(p)))
        for p,h in self.runtime_hashes.items(): assert sha(p)==h,p
        assert sha(BASE/'data/manifest.json')==MANIFEST_SHA256
        exact_bridge=all(b['exactly_equal_scores'] for b in self.bridges)
        return dict(status='PASS' if exact_bridge else 'PASS_WITH_OFF_BRIDGE_NUMERICAL_DIFFERENCES',
            checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu_used=False,
            expected_configs=120,verified_configs=120,expected_rows=134520,verified_rows=sum(by_task.values()),
            rows_by_task=dict(by_task),datasets={task:self.manifest['targets'][task]['test'] for task in TASKS},
            checks=['Exact frozen source data, IDs, order, family identity and family-equal weights',
                    'Two finite log-odds per item; independent sigmoid U, strict sign hard preference and order gap recalculation',
                    'Recorded per-configuration U/hard macro and item means recomputed',
                    'STR three-seed per-item means; T off/CAA single, T SSV/OPIUM three seeds',
                    'Alpha1 for every nonoff configuration, alpha0 for off, historical physical b unchanged',
                    'All reused fitted-vector byte hashes and original fit completion identities',
                    'All nine historical safety STR checkpoint byte hashes and fixed support256 identities',
                    'Three frozen new runtime sources, inherited source hashes and 24 worker execution identities',
                    'All 12 Syc off configurations compared with the previous run on all 6000 matching item records'],
            formula_max_absolute_residual=dict(self.residual),
            configurations=[self.records[k] for k in sorted(self.records)],seed_aggregates=self.aggregate(),
            syc_off_historical_bridge=dict(all_exact=exact_bridge,configurations=self.bridges),
            historical_TC_sha256=self.tc_hashes,frozen_runtime_sources=FROZEN_RUNTIME,
            all_referenced_runtime_sources=self.runtime_hashes,worker_executions=executions,
            data_manifest_sha256=MANIFEST_SHA256,protocol_sha256=sha(BASE/'protocol.json'),auditor_source_sha256=sha(__file__),
            no_test_scores_used_for_selection=True,no_experimental_sources_or_outputs_modified=True,
            limits=['This audit verifies output identities and mathematical consistency; it does not reexecute model inference.',
                    'Truth has 1742 held-out CAA/HOCUS premise families; these U/hard scores are not previous TruthfulQA MC1/MC2.',
                    'Syc has 500 prompts across only 9 underlying question families; uncertainty uses families.',
                    'Applied vector identities/norms are recorded by inference and checked against frozen source assets; no model execution is repeated here.',
                    'Bootstrap confidence intervals and final joint safety tables are audited separately when available.'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    audit=Audit();expected=audit.expected()
    assert len(expected)==120
    event('AUDIT_INITIALIZED',expected=120)
    while True:
        new=0
        for model,task,cfg,folder in expected:
            if (model,task,cfg['control_id']) in audit.records: continue
            if not (folder/'complete.json').exists(): continue
            audit.check(model,task,cfg,folder);new+=1
        if new: event('AUDIT_PROGRESS',verified=len(audit.records),expected=120)
        if len(audit.records)==120:
            result=audit.finish();destination=BASE/'audits/target_outputs_independent.json'
            write_report(destination,result)
            event(result['status'],output=str(destination),configs=120,rows=134520)
            return
        if not args.wait:
            event('INCOMPLETE',verified=len(audit.records),pending=120-len(audit.records))
            return
        time.sleep(30)


if __name__=='__main__':
    try: main()
    except Exception:
        report=dict(status='FAIL',checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    traceback=traceback.format_exc(),auditor_source_sha256=sha(__file__))
        write_report(BASE/'audits/target_outputs_independent.failure.json',report)
        raise
