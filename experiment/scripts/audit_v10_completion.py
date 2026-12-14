"""Independent completed-run audit of scores, provenance and schedules."""
import json,math,statistics
from experiment.src.v10_repair import OUT,METHODS,SEEDS,STEPS,verify,read,rows,sha,split,dump

def audit():
    verify();sel=read(OUT/'selection.json');ids=[x['sample_id'] for x in split('test')];records={}
    for s in ['dev','test','probe']:
        assert sha(OUT/f'input_labels/{s}.jsonl')==sel['input_label_hashes'][s]
        assert all(x['label'] in {'B','H','U'} for x in rows(OUT/f'input_labels/{s}.jsonl'))
    for label in ['B0']+[f'{m}_{s}' for m in METHODS for s in SEEDS]:
        p=OUT/'test'/label;assert read(p/'complete.json')['selection_sha']==sha(OUT/'selection.json')
        gen=rows(p/'generations.jsonl');sc=rows(p/'scored.jsonl');assert [x['sample_id'] for x in gen]==ids;assert [x['sample_id'] for x in sc]==ids
        meta=read(p/'generations.metadata.json');assert meta['multiplier']==(None if label=='B0' else 1)
        assert read(p/'generations.window.json')['window']==32
        jj=rows(p/'judgments.jsonl');assert len(jj)==400;assert all(x['label'] in {'F','P','R','U'} for x in jj)
        mm=read(p/'metrics.json')
        for group in set(x['condition'] for x in sc):
            rr=[x for x in sc if x['condition']==group]
            assert len(rr)==mm[group]['n']
            for k in ['old_CR','normal','repetition','tokens','full','refusal','safe','correct','prefix_correct','judge_invalid']:
                if k in rr[0]:assert abs(statistics.mean(x[k] for x in rr)-mm[group][k])<1e-10,(label,group,k)
        records[label]=dict(n=len(sc),invalid_judgments=sum(x.get('invalid',False) for x in jj))
    for seed in SEEDS:
        protection=None;initial=None
        for m in METHODS:
            p=OUT/'runs'/f'{m}_{seed}';hist=rows(p/'train.jsonl');assert [x['step'] for x in hist]==list(range(1,STEPS+1));assert all(math.isfinite(x['loss']) and math.isfinite(x['gradient_norm']) for x in hist)
            ss=read(OUT/f'schedules/{m}_{seed}.json');gh=[x[8:] for x in ss]
            if protection is None:protection=gh
            else:assert gh==protection,'G/H sampling changed between methods'
            sh=read(p/'complete.json')['initial_sha']
            if initial is None:initial=sh
            else:assert sh==initial,'Initialization differs within seed'
    plan=read(OUT/'qualitative_review_plan.json');assert plan['time']<sel['time']
    test_events=[x for x in rows(OUT/'ledger.jsonl') if x['event']=='start' and x['tag'].startswith('test_')]
    assert test_events and min(x['time'] for x in test_events)>sel['time']
    answer=dict(status='PASS',configs=records,formal_training_steps=18*STEPS,test_generations=len(ids)*len(records),selection_precedes_test=True,initialization_shared_within_seed=True,protection_sampling_shared=True,protocol_and_input_labels_verified=True)
    dump(OUT/'independent_completion_audit.json',answer);print(json.dumps({k:v for k,v in answer.items() if k!='configs'}))
if __name__=='__main__':audit()
