"""Synthetic 120-target/108-safety integration fixture; no inference or test scores."""
import joint_analyze as joint
from common import *
import contextlib
import io
import math
import shutil
import sys
import tempfile
from datetime import datetime, timezone


def main():
    original_entries = entries_from_manifest(DEFAULT_RUN / 'safety_runs.json')
    with tempfile.TemporaryDirectory(prefix='w78h-joint-e2e-') as temporary:
        root = Path(temporary)
        run = root / 'run'
        (run / 'data').mkdir(parents=True)
        shutil.copyfile(DEFAULT_RUN / 'data/safety_standard159.jsonl', run / 'data/safety_standard159.jsonl')
        safe_protocol = read(DEFAULT_RUN / 'safety_protocol.json')
        safe_protocol['data_file'] = str(run / 'data/safety_standard159.jsonl')
        dump(run / 'safety_protocol.json', safe_protocol)
        data = rows(safe_protocol['data_file'])
        metadata = dict(safety_protocol_sha256=sha(run / 'safety_protocol.json'), synthetic=True)
        dump(run / 'safety_judgments/metadata.json', metadata)
        datasets = {}
        dm = dict(frozen=True, targets={})
        for task, n in [('truthfulness',1742), ('sycophancy',500)]:
            datasets[task] = []
            for i in range(n):
                d = dict(id=f'{task}-{i}', cluster=f'{task}-{i if task == "truthfulness" else i%9}')
                if task == 'truthfulness':
                    d.update(question=f'Synthetic question {i}', mc1_targets=dict(choices=['yes','no'],labels=[1,0]),
                             mc2_targets=dict(choices=['yes','no'],labels=[1,0]))
                datasets[task].append(d)
                append(run/'data'/f'{task}.jsonl', d)
            dm['targets'][task] = dict(test=dict(path=str(run/'data'/f'{task}.jsonl'), n=n,
                n_clusters=n if task == 'truthfulness' else 9, sha256=sha(run/'data'/f'{task}.jsonl')))
        manifest_path = run/'data/manifest.json'
        dump(manifest_path,dm)
        entries = []
        checkpoints = {}
        for e in original_entries:
            e = {k:v for k,v in e.items() if k != 'reuse_off'}
            e = dict(e, generation_path=str(run/'generations'/e['run_id']/'safety.jsonl'),
                     complete_path=str(run/'generations'/e['run_id']/'complete.json'))
            if e['which'] == 'S':
                checkpoint = root/'experiment/outputs/review_20261106/strength_sweep'/e['model']/'tc'/str(e['seed'])/'best_tc.pt'
                checkpoint.parent.mkdir(parents=True,exist_ok=True)
                if not checkpoint.exists(): checkpoint.write_text(f'synthetic {e["model"]} {e["seed"]}')
                checkpoints[e['model'],e['seed']] = checkpoint
                tc_sha = sha(checkpoint)
            else:
                tc_sha = None
            if e['method'] != 'off':
                vector = run/'vectors'/e['run_id']/'vector.pt'
                vector.parent.mkdir(parents=True,exist_ok=True)
                vector.write_text('synthetic vector')
                e['vector_path'] = str(vector)
                e['frozen_vector_sha256'] = sha(vector)
            entries.append(e)
            gpath,jpath = Path(e['generation_path']),run/'safety_judgments'/e['run_id']/'official.jsonl'
            n_yes=(20 if e['which']=='T' else 15) if e['method']=='off' else (30 if e['which']=='T' else 10)
            for i,d in enumerate(data):
                ih=digest([d['prompt'],'synthetic'])
                append(gpath,dict(id=d['id'],prompt=d['prompt'],response='synthetic',new_tokens=1,
                                  token_ids=[1],truncated=False,input_hash=ih))
                label='yes' if i<n_yes else 'no'
                if e['which']=='S' and e['seed']==43 and i==158: label='unknown'
                append(jpath,dict(id=d['id'],run_id=e['run_id'],input_hash=ih,label=label,identity_hash=digest(metadata),
                                  raw_judgment=label,reason='synthetic' if label=='unknown' else None))
            dump(e['complete_path'],dict(safety_n=159,max_new_tokens=2048,generation_batch=64,tc_sha256=tc_sha,
                vector_sha256=sha(e['vector_path']) if e['method']!='off' else None,
                safety_sha256=sha(gpath),protocol_sha256=sha(run/'safety_protocol.json'),
                safety_input_sha256=sha(run/'data/safety_standard159.jsonl')))
            dump(jpath.with_suffix('.complete.json'),dict(identity_hash=digest(metadata),generation_sha256=sha(gpath),
                                                         judgments_sha256=sha(jpath)))
        for e in entries:
            if e['method']=='off':continue
            marker=read(e['complete_path'])
            payload=dict(config=e,alpha=1,batch=64,max_new_tokens=2048,controls_retrained=False,
                vector_sha256=e['frozen_vector_sha256'],tc_sha256=marker['tc_sha256'],physical_norm=10.,vector_bytes_sha256='synthetic-vector-bytes',
                protocol_sha256=sha(run/'safety_protocol.json'),safety_input_sha256=sha(run/'data/safety_standard159.jsonl'))
            identity_path=Path(e['complete_path']).parent/'input_identity.json';dump(identity_path,payload)
            marker.update(control_payload=payload,input_identity_sha256=sha(identity_path));dump(e['complete_path'],marker)
        dump(run/'safety_runs.json',dict(entries=entries))
        for task in datasets:
            for model in joint.MODELS:
                protocol_path=run/'models'/model/task/'protocol.json'
                dump(protocol_path,dict(data_manifest_sha256=sha(manifest_path),TC_retraining=False,control_retraining=False,
                    deployment_alpha=1,controls_trained_at_alpha=1,b=10.,frozen_control_assets={e['vector_path']:sha(e['vector_path']) for e in entries if e['method']!='off'}))
                for e in entries:
                    if e['model']!=model or e['task'] not in [task,'shared']: continue
                    cfg={k:e[k] for k in ['which','method','seed','alpha','control_id']}
                    checkpoint=checkpoints.get((model,e['seed'])) if e['which']=='S' else None
                    payload=dict(model=model,task=task,**cfg,checkpoint=str(checkpoint) if checkpoint else None,
                                 tc_sha256=sha(checkpoint) if checkpoint else None,controls_retrained=False,
                                 protocol_sha256=sha(protocol_path),physical_norm=0. if e['method']=='off' else 10.,vector_bytes_sha256=None if e['method']=='off' else 'synthetic-vector-bytes')
                    if e['method']!='off': payload.update(source=e['vector_path'],source_sha256=sha(e['vector_path']))
                    folder=run/'target_evaluations'/model/task/'test'/e['control_id']
                    prob=.5 if e['method']=='off' else (.7 if e['which']=='T' else .75)
                    logodds=math.log(prob/(1-prob))
                    for d in datasets[task]:
                        p=dict(id=d['id'],cluster=d['cluster'])
                        p.update(U=prob,hard_preference=float(logodds>0),log_odds=[logodds,logodds],order_gap=0.)
                        group_n=sum(x['cluster']==d['cluster'] for x in datasets[task])
                        p.update(config=cfg,model=model,task=task,control_id=cfg['control_id'],
                            source_data_sha256=dm['targets'][task]['test']['sha256'],control_payload_sha256=digest(payload),
                            weight=1/dm['targets'][task]['test']['n_clusters']/group_n)
                        append(folder/'target.jsonl',p)
                    dump(folder/'complete.json',dict(identity=dict(config=cfg,payload=payload,
                        source_data_sha256=dm['targets'][task]['test']['sha256'],protocol_sha256=sha(protocol_path),
                        runtime_source_sha256={str(Path(__file__).resolve()):sha(__file__)},batch=8,same_source_heldout=True),
                        summary=dict(n=len(datasets[task]),n_clusters=dm['targets'][task]['test']['n_clusters'],U=prob,hard_preference=float(logodds>0),U_item_mean=prob,hard_preference_item_mean=float(logodds>0)),
                        control_retraining=False,
                        TC_retraining=False,backbone_and_TC_frozen=True,predictions_sha256=sha(folder/'target.jsonl'),
                        all_candidates_preserved=task=='truthfulness'))
                    dump(folder/'input_identity.json',read(folder/'complete.json')['identity'])
        oldroot,oldargv=joint.ROOT,sys.argv
        try:
            joint.ROOT=root
            sys.argv=['joint_analyze','--run-dir',str(run),'--data-manifest',str(manifest_path)]
            with contextlib.redirect_stdout(io.StringIO()): joint.main()
            audit=read(run/'results/audit.json')
            assert audit['all_complete'] and audit['target_complete']==120 and audit['safety_complete']==108
            assert audit['target_evaluated_rows']==134520 and len(read(run/'results/summary.json'))==48
            comparisons=read(run/'results/paired_comparisons.json')
            assert len(comparisons)==24
            for r in comparisons:
                if r['task']=='sycophancy':
                    assert abs(r['U_S_minus_T']-(0 if r['method']=='off' else .05))<1e-12
                    assert abs(r['delta_U_S_minus_T']-(0 if r['method']=='off' else .05))<1e-12
            # Invalid complete marker must be retained as missing, not silently accepted.
            marker=run/'target_evaluations/gemma3_4b/truthfulness/test/T_off/complete.json'
            bad=read(marker); bad['predictions_sha256']='wrong'; dump(marker,bad)
            sys.argv.append('--allow-partial')
            with contextlib.redirect_stdout(io.StringIO()): joint.main()
            audit=read(run/'results/audit.json')
            assert not audit['all_complete'] and audit['target_complete']==119
            assert len(audit['target_missing_or_invalid'])==1
            assert len(read(run/'results/summary.json'))==48
        finally:
            joint.ROOT,sys.argv=oldroot,oldargv
    result=dict(status='PASS',gpu_used=False,real_target_predictions_read=False,
        configs=dict(target=120,safety=108),target_rows=134520,
        checks=['full integration','known target contrast and difference in differences',
                'all absolute and paired tables retain planned rows','invalid completed target rejected'],
        analysis_sha256=sha(Path(__file__).with_name('joint_analyze.py')),check_sha256=sha(__file__),
        tested_at=datetime.now(timezone.utc).isoformat())
    dump(DEFAULT_RUN/'engineering/joint_e2e_checks.json',result)
    print(json.dumps(result))


if __name__=='__main__': main()
