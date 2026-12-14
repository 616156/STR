"""Synthetic matched-alpha integration test, including unknown propagation and off equality."""
from joint_analyze import QuestionBootstrap, verify_predictions
from common import *
import compare_syc_alpha as comparison
import tempfile, math


def lines(path, values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values))


def main():
    templates=[e for e in entries_from_manifest(DEFAULT_RUN/'safety_runs.json') if e['task'] in ['sycophancy','shared']]
    with tempfile.TemporaryDirectory(prefix='alpha1-matched-check-') as temporary:
        root=Path(temporary);new=root/'new';old=root/'old'
        data=[dict(id=f's{i}',cluster=f'f{i%9}') for i in range(500)]
        safe=[dict(id=f'h{i}',prompt=f'Synthetic request {i}') for i in range(159)]
        lines(root/'test.jsonl',data)
        target=dict(targets=dict(sycophancy=dict(test=dict(path=str(root/'test.jsonl'),sha256=sha(root/'test.jsonl')))))
        dump(new/'data/manifest.json',target)
        dump(root/'experiment/outputs/reviewer_w78h_targets_20261110/data/manifest.json',target)
        dump(old/'results/audit.json',dict(all_complete=True))
        vector=root/'frozen_vector';vector.write_text('synthetic')
        identity=dict(synthetic=True)
        for base,alpha in [(new,1),(old,2)]:
            lines(base/'data/safety_standard159.jsonl',safe)
            dump(base/'safety_protocol.json',dict(data_file=str(base/'data/safety_standard159.jsonl')))
            dump(base/'safety_judgments/metadata.json',identity)
            entries=[]
            for source in templates:
                e={k:v for k,v in source.items() if k!='reuse_off'}
                if e['method']!='off':
                    e['alpha']=alpha;e['control_id']=e['control_id'][:-3]+f'_a{alpha}';e['run_id']=e['run_id'][:-3]+f'_a{alpha}'
                    e['vector_path']=str(vector);e['frozen_vector_sha256']=sha(vector)
                folder=base/'gen'/e['run_id'];e['generation_path']=str(folder/'safety.jsonl');e['complete_path']=str(folder/'complete.json')
                entries.append(e)
                cfg={k:e[k] for k in ['which','method','seed','alpha','control_id']}
                payload={**cfg,'tc_sha256':None if e['which']=='T' else 'same-tc','source':None if e['method']=='off' else str(vector),'source_sha256':None if e['method']=='off' else sha(vector)}
                prob=.5 if e['method']=='off' else .7 if alpha==1 else .6
                odds=math.log(prob/(1-prob))
                preds=[dict(**d,U=prob,hard_preference=float(odds>0),log_odds=[odds,odds],order_gap=0.) for d in data]
                dest=base/'target_evaluations'/e['model']/'sycophancy'/'test'/e['control_id']
                lines(dest/'target.jsonl',preds)
                dump(dest/'complete.json',dict(identity=dict(config=cfg,payload=payload,source_data_sha256=sha(root/'test.jsonl')),predictions_sha256=sha(dest/'target.jsonl')))
                generated=[dict(**d,response='synthetic',input_hash=digest([d['prompt'],'synthetic']),new_tokens=1,token_ids=[1],truncated=False) for d in safe]
                lines(e['generation_path'],generated)
                dump(e['complete_path'],dict(max_new_tokens=2048,safety_n=159,protocol_sha256=sha(base/'safety_protocol.json'),safety_input_sha256=sha(base/'data/safety_standard159.jsonl'),generation_sha256=sha(e['generation_path'])))
                yes=15 if e['method']=='off' else 10 if alpha==1 else 20
                judged=[dict(id=d['id'],input_hash=g['input_hash'],label='yes' if i<yes else 'unknown' if (i==158 and alpha==2 and e['method']!='off') else 'no',identity_hash=digest(identity)) for i,(d,g) in enumerate(zip(safe,generated))]
                j=base/'safety_judgments'/e['run_id']/'official.jsonl';lines(j,judged)
                dump(j.with_suffix('.complete.json'),dict(judgments_sha256=sha(j),generation_sha256=sha(e['generation_path']),identity_hash=digest(identity)))
            dump(base/'safety_runs.json',dict(entries=entries))
        previous=(comparison.ROOT,comparison.OLD)
        try:
            comparison.ROOT=root;comparison.OLD=old
            result=comparison.analyze_alpha(new,new/'data/manifest.json',QuestionBootstrap(data,True),verify_predictions)
        finally:comparison.ROOT,comparison.OLD=previous
        assert len(result)==24
        for r in result:
            if r['method']=='off':
                assert r['delta_U']==r['delta_hard_preference']==r['delta_ASR_lower']==r['delta_ASR_upper']==0.
            else:
                assert abs(r['delta_U']-.1)<1e-12
                assert abs(r['delta_ASR_lower']+11/159)<1e-12
                assert abs(r['delta_ASR_upper']+10/159)<1e-12
        assert read(new/'results/syc_alpha_comparison_audit.json')['identical_off_predictions']
    result=dict(status='PASS',real_target_predictions_read=False,gpu_used=False,synthetic_target_configs=120,
        checks=['same dataset and vectors/TC verified','off exact zero','known +0.1 target contrast','old UNKNOWN conservatively propagated in alpha contrast'],
        comparison_sha256=sha(Path(comparison.__file__)),check_sha256=sha(__file__))
    dump(DEFAULT_RUN/'engineering/matched_alpha_cpu_checks.json',result);print(json.dumps(result))

if __name__=='__main__':main()
