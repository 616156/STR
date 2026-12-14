"""Independent raw-answer, reproduction, pairing, and weight audit; no inference."""
from pathlib import Path
from experiment.src.run_v6_3_distractor_supervision import OUT,PREV,OLD,CS,METHODS,guard
from experiment.src.v6_3_weights import coefficient
from experiment.src.v6_faithfulness_metrics import read,read_rows,score_text,dump,sha

def validate(out=OUT):
    guard(out);a=read(out/'completion_audit.json');assert a['status']=='PASS' and a['S0_reproduction_exact']
    registration=read(out/'analysis_registration.json');assert all(sha(p)==h for p,h in registration['files'].items())
    count=0
    for split in ['train','dev']:
        rows={x['sample_id']:x for x in read_rows(OLD/f'data/{split}.jsonl')};base={x['sample_id']:x for x in read_rows(OLD/f'baseline/{split}.jsonl')}
        for m in METHODS:
            for step in ([2000] if split=='train' else [0,500,1000,1500,2000]):
                for r in read_rows(out/f'runs/{m}/42/{split}_step{step}_m2.jsonl'):
                    s=score_text(rows[r['sample_id']],r['raw_output']);assert s['em']==r['em'] and s['f1']==r['f1'] and s['normalized_answer']==r['normalized_answer']
                    assert r['prompt_token_ids']==base[r['sample_id']]['prompt_token_ids'] and r['padded_prompt_length']==base[r['sample_id']]['padded_prompt_length']
                    assert r['completed_normally']==(r['generated_token_ids'][-1] in [1,107]);assert r['stop_reason']==('eos' if r['completed_normally'] else 'budget');count+=1
    old=read(PREV/'runs/S/42/history.json');new=read(out/'runs/S0/42/history.json')
    for x,y in zip(old,new):
        for key in ['loss','gradient_norm','update_norm','direction_norm','learning_rate','adam_step']:assert x[key]==y[key],(x['step'],key)
    p=read(out/'protocol.json');env=read(out/'environment_gpu6_S0.json');oldenv=read(PREV/'environment_gpu7_S.json');assert all(env[k]==oldenv[k] for k in ['python','torch','transformers','cuda'])
    masks=read(out/'masks_weights.json');assert masks['strict_correct_abnormal_count']==0
    for sid,v in masks['samples'].items():
        assert v['q']==(v['r'] and v['completed_normally'])
        assert v['ce_weights']=={m:coefficient(m,v['condition'],v['r'],p['config']['schedule_weights']) for m in METHODS}
    assert not read(out/'paired_statistics.json')['train_bootstrap'] and not read(out/'train_paired_transitions.json')['train_bootstrap']
    metrics={m:read(out/f'runs/{m}/42/train_evaluation.json')['metrics'] for m in METHODS}
    for ref,cur in [('S0','R'),('K','R'),('S0','K')]:
        pair=read(out/'train_paired_transitions.json')['comparisons'][cur+'-'+ref]
        for c in ['D1','D2','D','NO']:
            key='H_'+c if c in ['D','NO'] else c;v=pair[c]['baseline_correct_stratum']
            assert v['new_harms']-v['recovered']==metrics[cur][key]['harms']-metrics[ref][key]['harms']
    checks=dict(status='PASS',raw_generations_rescored=count,all_prompt_ids_and_baseline_batch_boundaries_match=True,all_EM_F1_normalization_and_stops_recomputed=True,S0_all_2000_updates_match_previous_loss_gradient_update_norm=True,registered_training_and_analysis_files_unchanged=True,environment_matches_previous=True,r_q_coefficients_checked=True,train_paired_transition_counts_checked=True,train_bootstrap=False)
    assert count==9504;dump(out/'independent_validation.json',checks);print(checks)
if __name__=='__main__':validate()
