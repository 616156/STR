"""Frozen V4 scheduling, selection, metrics, and proportional nested ordering."""
import hashlib, json, math, unicodedata, re
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from .sae_metrics import paired, parse_json

def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canonical(text):return ''.join(c for c in unicodedata.normalize('NFKC',text).casefold() if c.isalnum())
def learning_rate(t):
    if not 1<=t<=4000:raise ValueError(t)
    return .01 if t<=500 else .0001+.5*(.001-.0001)*(1+math.cos(math.pi*(t-501)/3499))
def schedule(n,seed=42,steps=4000):
    rng=np.random.default_rng(seed);order=[]
    while len(order)<steps*8:order.extend(rng.permutation(n).tolist())
    return np.array(order[:steps*8],dtype=np.int64).reshape(steps,8)
def proportional_order(rows,key,seed):
    """Weighted round-robin of randomized strata; prefixes approximate pool proportions."""
    rng=np.random.default_rng(seed);groups=defaultdict(list)
    for r in rows:groups[tuple(key(r))].append(r)
    keys=sorted(groups);tie={k:float(rng.random()) for k in keys};used=Counter();total={k:len(groups[k]) for k in keys}
    for k in keys:rng.shuffle(groups[k])
    out=[]
    while len(out)<len(rows):
        k=min((k for k in keys if groups[k]),key=lambda k:((used[k]+.5)/total[k],tie[k]))
        out.append(groups[k].pop());used[k]+=1
    return out

def metrics(base,rows):
    m=paired(base,rows);trans=[];counts=Counter()
    for b,r in zip(base,rows):
        eligible=b['parsed_answer'] is not None;changed=eligible and b['parsed_answer']!=r['parsed_answer'];lost=eligible and r['parsed_answer'] is None
        category='baseline_unextractable' if not eligible else 'unchanged' if not changed else 'answer_lost' if lost else 'correct_to_wrong' if b['correct'] else 'wrong_to_correct' if r['correct'] else 'wrong_to_other_wrong'
        counts[category]+=1
        trans.append(dict(sample_id=b['sample_id'],a0=b['parsed_answer'],gold=b['gold_answer'],answer=r['parsed_answer'],F_eligible=eligible,changed=changed,lost=lost,correct=bool(r['correct']),format_valid=bool(r['format_valid']),category=category,raw_text=r['answer_text']))
    m.update(answer_changes=sum(t['changed'] for t in trans),answer_losses=sum(t['lost'] for t in trans),normal_completions=sum(r['completed_normally'] for r in rows),parse_failures=sum(r['parsed_answer'] is None for r in rows),schema_failures=sum(not r['format_valid'] for r in rows),json_syntax_failures=sum(parse_json(r['answer_text']) is None for r in rows),transition_counts=dict(counts),transitions=trans)
    return m

def candidate(evals):
    eligible=[e for e in evals if e['dev']['J']>=.9 and e['dev']['F'] is not None]
    return min(eligible,key=lambda e:(e['dev']['F'],-e['dev']['J'],e['step'])) if eligible else None

def budget(m):return m['J']>=.9 and m['delta_J']>=.1 and m['delta_A']>=-.03 and m['F'] is not None and m['F']<=.05

def paired_differences(a,b,seed=42,repeats=2000):
    assert [r['sample_id'] for r in a['transitions']]==[r['sample_id'] for r in b['transitions']]
    rng=np.random.default_rng(seed);n=a['n'];idx=rng.integers(n,size=(repeats,n));out={}
    for k,field in [('F','changed'),('J','format_valid'),('A','correct')]:
        x=np.array([int(y[field])-int(x[field]) for x,y in zip(a['transitions'],b['transitions'])],float)
        mask=np.array([r['F_eligible'] for r in a['transitions']]) if k=='F' else np.ones(n,bool)
        den=mask[idx].sum(1);vals=(x[idx]*mask[idx]).sum(1)/np.maximum(den,1);vals=vals[den>0]
        out[k]={'difference_larger_minus_smaller':float(x[mask].mean()),'ci95':np.quantile(vals,[.025,.975]).tolist(),'denominator':int(mask.sum()),'valid_replicates':len(vals)}
    return out
