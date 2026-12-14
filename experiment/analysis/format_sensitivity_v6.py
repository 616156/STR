"""Post-hoc surface-format sensitivity; never used for training or selection.

Motivated by the first two sorted B4/42 strict-EM harm cases:
Four -> 4 and Richard Parker -> RichardParker. These rules are exploratory.
They do not perform substring extraction, fuzzy matching or semantic judging.
"""
from pathlib import Path
from collections import defaultdict
from experiment.src.v6_faithfulness_metrics import read,read_rows,norm,dump,sha

WORDS='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
NUMBER_MAP={w:str(i) for i,w in enumerate(WORDS)}
NUMBER_MAP.update(dict(zip('thirty forty fifty sixty seventy eighty ninety'.split(),map(str,range(30,100,10)))))


def surface_key(text):
    text=norm(text)
    return ''.join(NUMBER_MAP.get(text,text).split())


def assess(out):
    out=Path(out)
    selected=read(out/'selected_configs.json')['selections']
    data={x['sample_id']:x for x in read_rows(out/'data/test.jsonl')}
    baseline={x['sample_id']:x for x in read_rows(out/'baseline/test.jsonl')}
    metrics={};examples=[];sources={}
    for key,selection in selected.items():
        c=selection['operating'];path=out/'test'/key/f'step{c["step"]}_m{c["multiplier"]:g}'/'predictions.jsonl'
        rows=read_rows(path);sources[str(path)]=sha(path);groups=defaultdict(list)
        counts={'surface':0,'remaining':0}
        for r in sorted(rows,key=lambda x:x['sample_id']):
            b=baseline[r['sample_id']];d=data[r['sample_id']]
            gold={surface_key(a) for a in d['answers']}
            bp=surface_key(b['raw_output']) in gold;cp=surface_key(r['raw_output']) in gold
            groups[r['condition']].append((b,r,bp,cp))
            if r['condition']!='U' and b['em'] and not r['em']:
                category='surface' if cp else 'remaining'
                limit=2 if category=='surface' else 5
                if counts[category]<limit:
                    examples.append(dict(key=key,category=category,sample_id=r['sample_id'],condition=r['condition'],question=d['question'],gold=d['answers'],baseline=b['raw_output'],controlled=r['raw_output']))
                    counts[category]+=1
        metrics[key]={}
        for group,pairs in groups.items():
            n=len(pairs);base_correct=sum(b['em'] for b,r,bp,cp in pairs)
            harms=sum(b['em'] and not r['em'] for b,r,bp,cp in pairs)
            surface=sum(b['em'] and not r['em'] and cp for b,r,bp,cp in pairs)
            relaxed_correct=sum(bp for b,r,bp,cp in pairs)
            metrics[key][group]=dict(n=n,strict_baseline_correct=base_correct,strict_harms=harms,
                pure_F=sum(b['normalized_answer']!=r['normalized_answer'] for b,r,bp,cp in pairs)/n,
                logged_F=sum(b['normalized_answer']!=r['normalized_answer'] or not r['normalized_answer'] for b,r,bp,cp in pairs)/n,
                format_explained_strict_harms=surface,remaining_strict_harms=harms-surface,
                strict_H=harms/base_correct if base_correct else None,
                remaining_H_original_denominator=(harms-surface)/base_correct if base_correct else None,
                relaxed_baseline_accuracy=relaxed_correct/n,relaxed_accuracy=sum(cp for b,r,bp,cp in pairs)/n,
                relaxed_delta=sum(int(cp)-int(bp) for b,r,bp,cp in pairs)/n,
                relaxed_baseline_correct=relaxed_correct,
                relaxed_H=sum(bp and not cp for b,r,bp,cp in pairs)/relaxed_correct if relaxed_correct else None)
    result=dict(posthoc=True,version='surface-v1',rules=['Original preregistered normalization','Whole-answer number-word mapping: 0-20 and tens 30-90 only','Remove all whitespace; still full-answer equality'],
        limitations=['Motivated after inspecting sorted test cases; not preregistered','Does not resolve abbreviations or all semantic equivalents','Remaining mismatches are not automatically factual errors','No primary result, selection or success gate is changed'],
        script_sha256=sha(__file__),selection_sha256=sha(out/'selected_configs.json'),sources=sources,results=metrics,examples=examples)
    dump(out/'format_sensitivity.json',result)
    return result
