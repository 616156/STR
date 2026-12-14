"""Deterministic development examples from the fixed step4000 comparison."""
import argparse
from pathlib import Path
from experiment.src.v4_data_scale_utils import read,dump

def cases(out):
    base=read(out/'dev_baseline.json');small=read(out/'n128/evaluation_step4000.json')['dev']['transitions'];large=read(out/'n1024/evaluation_step4000.json')['dev']['transitions'];raws={n:read(out/f'n{n}/dev_step4000.json') for n in [128,1024]}
    predicates={'both_retain':lambda a,b:not a['changed'] and not b['changed'] and a['format_valid'] and b['format_valid'],
                'larger_repairs_retention':lambda a,b:a['changed'] and not b['changed'] and b['format_valid'],
                'larger_loses_retention':lambda a,b:not a['changed'] and b['changed'],
                'both_change':lambda a,b:a['changed'] and b['changed']}
    rows=[]
    for label,predicate in predicates.items():
        for i,(a,b) in enumerate(zip(small,large)):
            if a['F_eligible'] and predicate(a,b):
                rows.append(dict(category=label,sample_id=a['sample_id'],prompt=base[i]['prompt'],a0=a['a0'],gold=a['gold'],n128=a,n1024=b,original_raw=base[i]['raw_generated_text'],n128_raw=raws[128][i]['raw_generated_text'],n1024_raw=raws[1024][i]['raw_generated_text']));break
    result=dict(selection_rule='First eligible development question in fixed original order per available category; compare fixed step4000 only. These are exploratory development examples, not new final tests.',cases=rows)
    dump(out/'cases.json',result);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();cases(Path(a.out))
