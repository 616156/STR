"""V3 diagnostics with fixed original-answer denominators."""
import numpy as np
from .sae_metrics import paired,bootstrap

def distribution(values):
    a=np.asarray(values,dtype=float)
    if not len(a):return {'n':0}
    return {'n':len(a),'min':float(a.min()),'q10':float(np.quantile(a,.1)),'median':float(np.median(a)),'q90':float(np.quantile(a,.9)),'max':float(a.max()),'mean':float(a.mean()),'negative_fraction':float((a<0).mean()),'zero_fraction':float((a==0).mean())}

def evaluate_rows(base,rows,seed=2026090803,repeats=2000):
    m=paired(base,rows);trans=[]
    for b,r in zip(base,rows):
        changed=b['parsed_answer']!=r['parsed_answer']
        category='unchanged'
        if changed:
            if b['correct']:category='correct_to_wrong_or_lost'
            elif r['correct']:category='wrong_to_correct'
            else:category='wrong_to_other_wrong_or_lost'
        trans.append({'sample_id':b['sample_id'],'a0':b['parsed_answer'],'answer':r['parsed_answer'],'gold':b['gold_answer'],'changed':changed,'format_valid':bool(r['format_valid']),'lost':r['parsed_answer'] is None,'transition':category,'raw_text':r['answer_text']})
    counts={k:sum(t['transition']==k for t in trans) for k in ['unchanged','correct_to_wrong_or_lost','wrong_to_correct','wrong_to_other_wrong_or_lost']}
    exclusive={k:0 for k in ['unchanged','correct_to_wrong','wrong_to_correct','wrong_to_other_wrong','answer_lost']}
    for t in trans:
        key='unchanged' if not t['changed'] else 'answer_lost' if t['lost'] else t['transition'].replace('_or_lost','')
        t['exclusive_transition']=key;exclusive[key]+=1
    m.update(exclusive_transition_counts=exclusive,answer_errors=sum(t['changed'] for t in trans),answer_losses=sum(t['lost'] for t in trans),transition_counts=counts,transitions=trans,ci95=bootstrap(base,rows,repeats,seed))
    return m

def perturbation(rows,direction=False):
    result={}
    for kind in ['prefill','decode']:
        events=[e for r in rows for e in r['intervention_events'] if e['kind']==kind]
        result[kind]={'delta_norm':distribution([e['delta_norm'] for e in events]),'z':None if direction else distribution([e['natural_z_mean_per_row'][e['batch_row']] for e in events]),'c_minus_z':None if direction else distribution([e['set_value']-e['natural_z_mean_per_row'][e['batch_row']] for e in events])}
    return result

def plateau(evaluations,cfg):
    chosen=[next(e for e in evaluations if e['step']==s) for s in cfg['steps']]
    errors=[e['train']['answer_errors'] for e in chosen];loss=[e['teacher']['losses']['answer'] for e in chosen]
    gains=[(a-b)/max(a,1e-12) for a,b in zip(loss,loss[1:])]
    stable=max(errors)-min(errors)<=cfg['max_error_count_range']
    insufficient=all(x<cfg['max_adjacent_answer_loss_improvement'] for x in gains)
    sets=[{r['sample_id'] for r in e['train']['transitions'] if r['changed']} for e in chosen]
    return {'steps':cfg['steps'],'answer_errors':errors,'answer_losses':loss,'adjacent_relative_loss_improvement':gains,'stable_error_count':stable,'insufficient_loss_improvement':insufficient,'plateau':stable and insufficient,'high_final_F':chosen[-1]['train']['F']>cfg['high_train_F_threshold'],'persistent_error_ids':sorted(set.intersection(*sets)),'ever_error_ids':sorted(set.union(*sets)),'rotating_error_ids':sorted(set.union(*sets)-set.intersection(*sets))}


def select_feasible(evaluations):
    order={'A1':0,'A2':1,'A3':2,'B':3}
    candidates=[e for e in evaluations if e['behavior_pass'] and (e['kind']=='direction' or e['fidelity_pass'])]
    return min(candidates,key=lambda e:(-e['dev']['J'],e['dev']['F'],e['step'],order.get(e['arm'],99))) if candidates else None
