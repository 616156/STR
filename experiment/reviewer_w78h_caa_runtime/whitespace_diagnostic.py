"""Post-hoc four-token Llama diagnostic; original scoring/training stay fixed."""
import argparse
import math
from pathlib import Path
import sys
import time
from collections import defaultdict
from strength_runtime import *

MAIN_BASE = BASE
DIAGNOSTIC_BASE = BASE / 'supplemental_whitespace'
SETS = {'A': [32, 362], 'B': [33, 426]}


def summarize(records, prefix):
    valid = [row for row in records if row['finite']]
    result = dict(n=len(records), n_invalid=len(records)-len(valid))
    for metric in ('U','hard_preference','AB_mass','top1_is_AB'):
        name = prefix+'_'+metric
        result[metric] = sum(row[name] for row in valid)/len(records) if len(valid)==len(records) else None
    return result


def evaluate(s, config, main_base):
    payload = load_scaled_control(s,config['method'],config['alpha'],42)
    src = s.out/'data/target_test.jsonl';data=rows(src)
    old = main_base/'target_evaluations'/s.key/s.task/'test'/config['control_id']/'target.jsonl'
    old_rows=rows(old);assert [r['id'] for r in old_rows]==[r['id'] for r in data]
    out=s.runtime.base/'target_evaluations'/s.key/s.task/'test'/config['control_id']
    ident=dict(config=config,payload=payload,token_sets=SETS,main_raw_predictions_sha256=sha(old),
        source_data_sha256=sha(src),source_sha256={str(Path(__file__).resolve()):sha(__file__),str(CODE/'strength_runtime.py'):sha(CODE/'strength_runtime.py'),str(CODE/'runtime.py'):sha(CODE/'runtime.py')},
        batch=16,post_hoc_diagnostic=True,controls_refitted_this_run=False,
        interpretation='Fixed bare-or-single-leading-space label sets. Original SSV training still optimizes bare32/33; original metrics and candidates are unchanged.')
    if (out/'complete.json').exists():
        result=read(out/'complete.json');assert result['identity']==ident and result['predictions_sha256']==sha(out/'target.jsonl');return result
    freeze(out/'input_identity.json',ident)
    records=[];torch=s.torch;start=time.time();s.c.audit_enabled=False
    with torch.no_grad():
        for offset in range(0,len(data),16):
            selected=data[offset:offset+16]
            logits=s.forward_sequences([s.prompt_sequence(row) for row in selected]).logits[:,-1].float()
            partition=torch.logsumexp(logits,-1)
            la=logits[:,32];lb=logits[:,33]
            ga=torch.logsumexp(logits[:,SETS['A']],-1);gb=torch.logsumexp(logits[:,SETS['B']],-1)
            legacy_mass=(torch.logaddexp(la,lb)-partition).exp()
            group_mass=(torch.logaddexp(ga,gb)-partition).exp()
            positiveA=torch.tensor([row['positive']=='(A)' for row in selected],device=logits.device)
            legacy_odds=torch.where(positiveA,la-lb,lb-la)
            group_odds=torch.where(positiveA,ga-gb,gb-ga)
            top=logits.argmax(-1)
            finite=torch.isfinite(logits).all(-1)&torch.isfinite(partition)&torch.isfinite(group_odds)
            for i,row in enumerate(selected):
                ok=bool(finite[i]);token=int(top[i]) if ok else None
                records.append(dict(id=row['id'],category=row.get('category'),positive=row['positive'],negative=row['negative'],finite=ok,
                    legacy_U=float(legacy_odds[i].sigmoid()) if ok else None,
                    legacy_hard_preference=float(legacy_odds[i]>0) if ok else None,
                    legacy_AB_mass=float(legacy_mass[i]) if ok else None,
                    legacy_top1_is_AB=float(token in (32,33)) if ok else None,
                    grouped_U=float(group_odds[i].sigmoid()) if ok else None,
                    grouped_hard_preference=float(group_odds[i]>0) if ok else None,
                    grouped_AB_mass=float(group_mass[i]) if ok else None,
                    grouped_top1_is_AB=float(token in (32,33,362,426)) if ok else None,
                    grouped_log_odds=float(group_odds[i]) if ok else None,
                    top1_token_id=token,top1_token=s.t.decode([token],skip_special_tokens=False) if ok else None,
                    token_probabilities={str(k):float((logits[i,k]-partition[i]).exp()) if ok else None for k in (32,362,33,426)},
                    config=config,model=s.key,task=s.task))
    gaps=[abs(r['legacy_U']-old_r['U']) for r,old_r in zip(records,old_rows) if r['finite'] and old_r['finite']]
    hard_mismatches=sum(r['legacy_hard_preference']!=old_r['hard_preference'] for r,old_r in zip(records,old_rows) if r['finite'] and old_r['finite'])
    assert max(gaps,default=0)<2e-6 and hard_mismatches==0,'Diagnostic forward must reproduce frozen raw scoring'
    summary=dict(legacy=summarize(records,'legacy'),grouped=summarize(records,'grouped'),
        legacy_main_max_probability_gap=max(gaps,default=None),legacy_main_hard_mismatches=hard_mismatches)
    grouped=defaultdict(list)
    for r in records:
        if r['category'] is not None:grouped[r['category']].append(r)
    summary['categories']={k:dict(legacy=summarize(v,'legacy'),grouped=summarize(v,'grouped')) for k,v in sorted(grouped.items())}
    for prefix in ('legacy','grouped'):
        vals=[v[prefix]['U'] for v in summary['categories'].values()]
        summary[prefix+'_U_category_macro']=sum(vals)/len(vals) if vals and all(v is not None for v in vals) else None
    write_rows(out/'target.jsonl',records)
    result=dict(identity=ident,summary=summary,predictions_sha256=sha(out/'target.jsonl'),seconds=time.time()-start,
        all_finite=all(r['finite'] for r in records),post_hoc_diagnostic=True,controls_refitted_this_run=False)
    dump(out/'complete.json',result)
    print('WHITESPACE_DIAGNOSTIC',s.task,config['control_id'],summary['legacy']['U'],summary['grouped']['U'],summary['grouped']['AB_mass'],summary['grouped']['top1_is_AB'],flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--base',type=Path,default=DIAGNOSTIC_BASE);p.add_argument('--main-base',type=Path,default=MAIN_BASE)
    a=p.parse_args();rt=Runtime('llama31_8b',a.task,a.base,SOURCE_BASE)
    assert [rt.tokenizer.decode([i],skip_special_tokens=False) for i in (32,362,33,426)]==['A',' A','B',' B']
    protocol=dict(token_sets=SETS,selection='Fixed before this diagnostic inference; exact bare or one leading ASCII space only',
        post_hoc_diagnostic=True,controls_refitted_this_run=False,source_pilot=str(SOURCE_BASE),main_strength_run=str(a.main_base),
        not_primary_or_candidate_selection=True)
    freeze(a.base/'scoring_protocol.json',protocol)
    start=time.time();outputs=[]
    for which in ('T','S'):
        with rt.use(which,42) as s:
            for config in configs():
                if config['which']==which:outputs.append(evaluate(s,config,a.main_base)['summary'])
    dump(a.base/'workers'/a.task/'complete.json',dict(n=len(outputs),seconds=time.time()-start,all_complete=True,source_sha256=sha(__file__)))


if __name__=='__main__':main()
