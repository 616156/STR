"""Supplemental read-only audit of per-update masks, probe weights and dev pairs.
No training, new model evaluations, new statistical contrasts, or selection rules.
"""
import math
from pathlib import Path
import torch
from experiment.src.run_v6_4_partial_distractor_repair import OUT,OLD,METHODS,CS,guard
from experiment.src.v6_4_weights import ETAS,coefficient
from experiment.src.v6_faithfulness_metrics import read,read_rows,dump,sha

def main():
    guard(OUT)
    schedule=read(OLD/'runs/B5/42/schedule.json')
    baseline={x['sample_id']:x for x in read_rows(OLD/'baseline/train.jsonl')}
    count=0;errors=[];component_errors=[]
    init={}
    for m in METHODS:
        folder=OUT/f'runs/{m}/42'
        history=read(folder/'history.json')
        for h,batch in zip(history,schedule):
            assert h['d_repair_weight']==ETAS[m] and h['train_multiplier']==2
            for c,ids in batch.items():
                t=h['terms'][c]
                ri=[bool(baseline[s]['em']) for s in ids]
                qi=[bool(baseline[s]['em'] and baseline[s]['completed_normally']) for s in ids]
                co=[coefficient(m,c,v) for v in ri]
                assert t['presented']==len(ids) and t['r']==sum(ri) and t['q']==sum(qi)
                assert t['nonzero_ce_coefficients']==sum(v>0 for v in co)
                assert t['ce_coefficient_sum']==sum(co)
                expected=t['ce_unweighted'] if c=='U' else t['keep_ce_common']+(ETAS[m]*t['repair_ce_common'] if c in ['D1','D2'] else 0)
                errors.append(abs(t['ce']-expected))
                assert math.isclose(t['ce'],expected,rel_tol=1e-6,abs_tol=1e-7)
                assert t['weight']==(1. if c=='U' else .25)
                count+=len(ids)
        for step in [0,500,1000,1500,2000]:
            g=read(folder/f'probe_step{step}_m2.json')
            raw=torch.load(folder/f'probe_step{step}_m2.pt',map_location='cpu',weights_only=False)
            vectors=raw['gradients']
            if step==0:init[m]=raw
            assert g['d_repair_weight']==ETAS[m]
            for c in CS[1:]:
                p=g['parts'][c]
                assert p['coefficient_sum']==p['r']+(ETAS[m]*(p['n']-p['r']) if c in ['D1','D2'] else 0)
                factor=ETAS[m] if c in ['D1','D2'] else 0
                assert math.isclose(p['repair_actual'],factor*p['repair'],rel_tol=1e-6,abs_tol=1e-7)
                assert math.isclose(p['keep_actual'],p['keep'],rel_tol=1e-6,abs_tol=1e-7)
                expected=factor*vectors[c+'_repair']
                diff=float((vectors[c+'_repair_actual']-expected).norm())
                rel=diff/max(float(expected.norm()),1e-10)
                component_errors.append(rel)
                assert rel<.005
    assert count==64000
    keys=['U','NO_keep','D_keep','D_repair','K']
    for m in METHODS:
        for k in keys:assert torch.equal(init[m]['gradients'][k],init['E0']['gradients'][k])
    basedev={x['sample_id']:x for x in read_rows(OLD/'baseline/dev.jsonl')}
    pairs=read(OUT/'dev_paired_transitions.json')['comparisons']
    for pair,groups in pairs.items():
        cur,ref=pair.split('-')
        a=read_rows(OUT/f'runs/{ref}/42/dev_step2000_m2.jsonl')
        b=read_rows(OUT/f'runs/{cur}/42/dev_step2000_m2.jsonl')
        for c,entry in groups.items():
            cs=['N','O'] if c=='NO' else ['D1','D2'] if c=='D' else [c]
            eligible=[(x,y) for x,y in zip(a,b) if x['condition'] in cs and basedev[x['sample_id']]['em']]
            expected=dict(both_kept=sum(x['em'] and y['em'] for x,y in eligible),both_harmed=sum(not x['em'] and not y['em'] for x,y in eligible),new_harms=sum(x['em'] and not y['em'] for x,y in eligible),recovered=sum(not x['em'] and y['em'] for x,y in eligible))
            assert entry['baseline_correct_stratum']==expected and entry['baseline_correct']==len(eligible)
    result=dict(status='PASS',sample_exposures_individually_checked=count,max_CE_decomposition_abs_error=max(errors),max_weighted_probe_gradient_relative_error=max(component_errors),all_initial_common_probe_gradients_exact=True,dev_pair_counts_independently_recomputed=True,no_new_model_evaluation=True,no_new_statistical_comparisons=True,script_sha256=sha(Path(__file__)))
    dump(OUT/'supplemental_audit.json',result);print(result)

if __name__=='__main__':main()
