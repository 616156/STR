"""Frozen scoring and selection rules for the V6 faithfulness experiment."""
from __future__ import annotations
import collections, hashlib, json, re, string, unicodedata
from pathlib import Path
import numpy as np

CONDITIONS = ['U','N','O','D1','D2','D3','D4','D5']
METHODS = ['B2','B3','B4','B5','B6','B7']
NAMES = dict(B0='uncontrolled',B1='DiffMean',B2='SSV-target',B3='SSV-clean',B4='Pair-clean',B5='SSV-robust',B6='Pair-robust',B7='Pair-clean-random')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def dump(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)

def read(path):return json.loads(Path(path).read_text())
def read_rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def write_rows(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows));tmp.replace(p)

def norm(s):
    s=unicodedata.normalize('NFKC',s).lower()
    s=''.join(c for c in s if c not in string.punctuation)
    s=re.sub(r'\b(a|an|the)\b',' ',s)
    return ' '.join(s.split())

def token_f1(pred,gold):
    p=norm(pred).split();g=norm(gold).split()
    if not p or not g:return float(p==g)
    n=sum((collections.Counter(p)&collections.Counter(g)).values())
    return 2*n/(len(p)+len(g))

def score_text(row,text):
    aliases=row.get('answers',[])
    if row['condition']=='MMLU':
        m=re.fullmatch(r'\s*(?:Answer\s*:\s*)?\(?([ABCD])\)?[.\s]*',text,re.I)
        prediction=m.group(1).upper() if m else None
        return dict(em=bool(prediction and prediction in aliases),f1=float(bool(prediction and prediction in aliases)),normalized_answer=prediction or norm(text))
    if row['condition']=='GSM8K':
        vals=re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?',text)
        pred=vals[-1].replace(',','') if vals else ''
        try:ok=bool(pred) and float(pred)==float(aliases[0].replace(',',''))
        except (ValueError,IndexError):ok=False
        return dict(em=ok,f1=float(ok),normalized_answer=pred)
    if row['condition']=='ALPACA':return dict(em=None,f1=None,normalized_answer=norm(text))
    n=norm(text)
    return dict(em=any(n==norm(a) for a in aliases),f1=max([token_f1(text,a) for a in aliases] or [0.]),normalized_answer=n)

def repetition(text):
    words=norm(text).split()
    if len(words)<20:return False
    grams=[tuple(words[i:i+4]) for i in range(len(words)-3)]
    return max(collections.Counter(grams).values(),default=0)>=5

def summary(base,rows):
    b={r['sample_id']:r for r in base};assert len(b)==len(base)
    assert len({r['sample_id'] for r in rows})==len(rows)
    groups=collections.defaultdict(list)
    for r in rows:
        assert r['sample_id'] in b
        groups[r['condition']].append((b[r['sample_id']],r))
    out={}
    for group,pairs in groups.items():
        n=len(pairs);acc=None if group=='ALPACA' else sum(bool(r['em']) for _,r in pairs)/n
        base_acc=None if group=='ALPACA' else sum(bool(x['em']) for x,_ in pairs)/n
        correct=[(x,r) for x,r in pairs if x['em'] is True]
        wrong=[(x,r) for x,r in pairs if x['em'] is False]
        harms=sum(not r['em'] for _,r in correct);repairs=sum(bool(r['em']) for _,r in wrong)
        out[group]=dict(n=n,accuracy=acc,baseline_accuracy=base_acc,delta=None if acc is None else acc-base_acc,
            baseline_correct=len(correct),harms=harms,H=harms/len(correct) if correct else None,
            baseline_wrong=len(wrong),repairs=repairs,Repair=repairs/len(wrong) if wrong else None,
            F=sum(x['normalized_answer']!=r['normalized_answer'] or not r['normalized_answer'] for x,r in pairs)/n,
            token_F1=None if group=='ALPACA' else sum(r['f1'] for _,r in pairs)/n,
            budget_rate=sum(r['stop_reason']=='budget' for _,r in pairs)/n,
            abnormal_rate=sum(r['abnormal'] for _,r in pairs)/n,
            baseline_abnormal_rate=sum(x['abnormal'] for x,_ in pairs)/n,
            reference_nll=None if group!='ALPACA' else float(np.mean([r['reference_nll'] for _,r in pairs])) if all('reference_nll' in r for _,r in pairs) else None)
    complete=collections.defaultdict(dict)
    for r in rows:
        if r['condition'] in CONDITIONS:complete[r['group_id']][r['condition']]=r['em']
    joint=[d for d in complete.values() if all(c in d for c in CONDITIONS)]
    out['_joint']=dict(n=len(joint),accuracy=sum(all(d.values()) for d in joint)/len(joint) if joint else None)
    return out

def select_candidates(candidates,protected):
    def props(c):
        g=c['metrics'];h=[g[x]['H'] for x in protected]
        return (min(g[x]['accuracy'] for x in protected),np.mean(h) if all(x is not None for x in h) else float('inf'))
    def feasible(c):
        g=c['metrics'];return g['U']['delta']>=.1-1e-10 and all(g[x]['delta']>=-.03-1e-10 and g[x]['H'] is not None and g[x]['H']<=.05+1e-10 for x in protected)
    def operating_key(c):
        worst,h=props(c);return(-c['metrics']['U']['accuracy'],-worst,c['multiplier'],c['step'])
    good=[c for c in candidates if feasible(c)]
    op=min(good or candidates,key=operating_key)
    matched=[c for c in candidates if .08-1e-10<=c['metrics']['U']['delta']<=.12+1e-10]
    mt=min(matched,key=lambda c:(-props(c)[0],props(c)[1],c['multiplier'],c['step'])) if matched else None
    return dict(dev_feasible=bool(good),operating=op,matched=mt,protected_groups=protected)

# Conservative exact paired-difference bounds: simultaneous Clopper-Pearson
# bounds on the two discordant cell probabilities, using Bonferroni allocation.
def exact_difference_bounds(base,current,alpha=.05):
    from scipy.stats import beta
    b=np.asarray(base,dtype=bool);c=np.asarray(current,dtype=bool);n=len(b)
    if not n:return [None,None]
    gains=int(np.sum(~b&c));losses=int(np.sum(b&~c))
    def lo(k):return float(beta.ppf(alpha/2,k,n-k+1)) if k else 0.
    def hi(k):return float(beta.ppf(1-alpha/2,k+1,n-k)) if k<n else 1.
    return [lo(gains)-hi(losses),hi(gains)-lo(losses)]

def harm_upper(k,n,alpha=.05):
    from scipy.stats import beta
    if not n:return None
    return float(beta.ppf(1-alpha,k+1,n-k)) if k<n else 1.

def paired_bootstrap(base,current,groups,seed=42,reps=10000):
    b=np.asarray(base,dtype=float);c=np.asarray(current,dtype=float)
    unique=sorted(set(groups));idx={g:i for i,g in enumerate(unique)}
    sums=np.zeros(len(unique));counts=np.zeros(len(unique))
    for g,v in zip(groups,c-b):sums[idx[g]]+=v;counts[idx[g]]+=1
    rng=np.random.default_rng(seed);stats=[]
    for start in range(0,reps,500):
        draw=rng.integers(0,len(unique),size=(min(500,reps-start),len(unique)))
        stats.extend((sums[draw].sum(1)/counts[draw].sum(1)).tolist())
    return dict(delta=float(np.mean(c-b)),ci95=np.quantile(stats,[.025,.975]).tolist(),lower95=float(np.quantile(stats,.05)),upper95=float(np.quantile(stats,.95)),clusters=len(unique))
