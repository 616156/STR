"""Read saved pilot artifacts only: no model load, generation, or optimization."""
import argparse,json,collections,hashlib
from pathlib import Path

def audit(out):
    def read(name):return json.loads((out/name).read_text())
    base={split:read(split+'_baseline.json') for split in ['train','validation']}
    refs=read('behavior_references.json');rep=read('representation_manifest.json')
    result={'scope':'audit of existing artifacts; no new model evaluations','baseline':{},'representation':{},'methods':{},'all_controlled_generations':0,'outputs_starting_open_brace':0,'outputs_starting_code_fence':0}
    for split,rows in base.items():
        result['baseline'][split]={'n':len(rows),'stop_counts':dict(collections.Counter(r['stop_reason'] for r in rows)),'extractable':sum(r['parsed_answer'] is not None for r in rows),'extractable_and_truncated':sum(r['parsed_answer'] is not None and r['truncated'] for r in rows),'correct':sum(r['correct'] for r in rows)}
        accepted=[r for r in rep[split]['records'] if r['accepted']]
        result['representation'][split]={'attempted_pairs':rep[split]['attempted'],'accepted_pairs':len(accepted),'unique_questions':len(set(r['sample_id'] for r in accepted))}
    result['behavior']={'n':len(refs['rows']),'a0_counts':dict(collections.Counter(r['a0'] for r in refs['rows'])),'gold_counts':dict(collections.Counter(r['gold_answer'] for r in refs['rows'])),'slot_argmax_disagreement':refs['argmax_disagreement_rate'],'example_target':refs['rows'][0]['target']}
    main={r['sample_id']:r['parsed_answer'] for r in base['train']};neq=0;den=0;missing=0
    for variant in [0,1]:
        js={r['sample_id']:r for r in read(f'repr_train_{variant}_json.json')}
        for r in rep['train']['records']:
            if not r['accepted'] or r['variant']!=variant:continue
            if main[r['sample_id']] is None:missing+=1;continue
            den+=1;neq+=js[r['sample_id']]['parsed_answer']!=main[r['sample_id']]
    result['representation']['train'].update(main_answer_comparable_pairs=den,main_answer_different_pairs=neq,main_answer_unextractable_pairs=missing)
    for method in ['target_only','full','direction','full_p3']:
        summary=read(method+'/summary.json');selected=summary['diagnostic_or_selected'];allrows=[row for p in (out/method).glob('validation_step*_c*.json') for row in json.loads(p.read_text())];history=[r for r in read(method+'/loss_history.json') if r['phase']=='joint']
        result['all_controlled_generations']+=len(allrows);result['outputs_starting_open_brace']+=sum(r['answer_text'].lstrip().startswith('{') for r in allrows);result['outputs_starting_code_fence']+=sum(r['answer_text'].lstrip().startswith('```') for r in allrows)
        rows=read(f'{method}/validation_step{selected["step"]}_c{selected["c_multiplier"]:g}.json')
        d={'evaluated_configurations':len(read(method+'/evaluations.json')),'generated_records':len(allrows),'selected_step':selected['step'],'selected_c_multiplier':selected['c_multiplier'],'selected_J':selected['J'],'selected_A':selected['A'],'selected_F':selected['F'],'selected_F_breakdown':dict(collections.Counter('lost_extractable' if n['parsed_answer'] is None else 'different_letter' for b,n in zip(base['validation'],rows) if b['parsed_answer'] is not None and b['parsed_answer']!=n['parsed_answer'])),'structure_loss_first10_mean':sum(r['target'] for r in history[:10])/10,'structure_loss_last10_mean':sum(r['target'] for r in history[-10:])/10,'steps_clipped':sum(r['gradient_norm_before_clip']>1 for r in history),'nonzero_combined_gradient_steps':{k:sum(r['gradient_norms'][k]>0 for r in history) for k in history[0]['gradient_norms']}}
        if method!='direction':
            z=[r['intervention_events'][0]['natural_z_mean_per_row'][r['intervention_events'][0]['batch_row']] for r in allrows];d.update(prefill_observations=len(z),prefill_target_naturally_positive=sum(v>0 for v in z),prefill_max_natural_z=max(z))
            d['post_training_diagnostics']=read(method+'/post_training_diagnostics.json')
        result['methods'][method]=d
    ids=read('split_ids.json');assert set(ids)=={'discovery','train','validation'}
    assert len(set(sum(ids.values(),[])))==sum(map(len,ids.values()))
    result['experiment_split_sizes']={k:len(v) for k,v in ids.items()}
    result['protocol_gate_enforced_by_training_entry']=False
    result['protocol_gate_evidence']='protocol_gate occurs in YAML; preparation records protocol metrics without checking these thresholds; training entry never reads protocol_gate.'
    target=out/'workflow_audit.json';target.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(str(target))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();audit(Path(a.out))
