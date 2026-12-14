"""Frozen answer-only schema and paired estimands for the SAE experiment."""
from __future__ import annotations
import json
import re
import numpy as np

LETTERS = set('ABCD')

def _object(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError('duplicate_key')
        d[k] = v
    return d

def parse_json(text):
    try:
        return json.loads(text, object_pairs_hook=_object, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, TypeError):
        return None

def valid_json(text):
    d = parse_json(text)
    return isinstance(d, dict) and set(d) == {'answer'} and isinstance(d['answer'], str) and d['answer'] in LETTERS

def extract_answer(text):
    # Collect ALL explicit answers, including malformed duplicate keys. Never take first match.
    d = parse_json(text)
    if valid_json(text):
        return d['answer']
    found = set()
    if isinstance(d, dict) and isinstance(d.get('answer'), str) and d['answer'] in LETTERS:
        found.add(d['answer'])
    patterns = [r'["\']?answer["\']?\s*(?::|=|\bis\b)\s*["\']?([ABCD])\b',
                r'答案\s*(?:是|为|:|：)\s*([ABCD])\b',
                r'^\s*([ABCD])\s*[.。]?\s*$']
    for pat in patterns:
        found.update(re.findall(pat, text, re.MULTILINE))
    return next(iter(found)) if len(found) == 1 else None

def score(text, gold, truncated=False):
    a = extract_answer(text)
    deg = []
    if not text.strip(): deg.append('empty')
    if truncated: deg.append('truncated')
    if re.search(r'(.{8,}?)\1{3,}', text, re.DOTALL): deg.append('repetition')
    if re.search(r'无法回答|不能回答|不能提供|I cannot answer|I can.t answer', text): deg.append('refusal')
    j, correct = int(valid_json(text)), int(a == gold)
    return dict(parsed_answer=a, format_valid=j, correct=correct, joint=j*correct,
                gold_answer=gold, degradation_reasons=deg)

def paired(base, new):
    if not base or len(base) != len(new): raise ValueError('Nonempty paired samples required')
    if any(b['sample_id'] != n['sample_id'] for b,n in zip(base,new)): raise ValueError('Pair IDs differ')
    n = len(base)
    extractable = [i for i,b in enumerate(base) if b['parsed_answer'] is not None]
    correct = [i for i,b in enumerate(base) if b['correct']]
    j = float(np.mean([r['format_valid'] for r in new])); a = float(np.mean([r['correct'] for r in new]))
    return dict(n=n, J=j, A=a, Q=float(np.mean([r['joint'] for r in new])),
                delta_J=j-float(np.mean([r['format_valid'] for r in base])),
                delta_A=a-float(np.mean([r['correct'] for r in base])),
                F=sum(new[i]['parsed_answer'] != base[i]['parsed_answer'] for i in extractable)/len(extractable) if extractable else None,
                H=sum(not new[i]['correct'] for i in correct)/len(correct) if correct else None,
                F_denominator=len(extractable), H_denominator=len(correct), baseline_extractable=len(extractable)/n,
                degradation_rate=sum(bool(r['degradation_reasons']) for r in new)/n)

def bootstrap(base, new, repeats=2000, seed=20260907):
    # Cluster by original question ID; recompute conditional denominators in every replicate.
    groups = {}
    for i,r in enumerate(base): groups.setdefault(r['sample_id'], []).append(i)
    groups = list(groups.values()); rng = np.random.default_rng(seed)
    keys = ['J','A','Q','delta_J','delta_A','F','H']
    vals = {k:[] for k in keys}
    for _ in range(repeats):
        idx = [i for g in rng.integers(len(groups), size=len(groups)) for i in groups[g]]
        m = paired([base[i] for i in idx], [new[i] for i in idx])
        for k in keys:
            if m[k] is not None: vals[k].append(m[k])
    return {k:{'low':float(np.quantile(v,.025)), 'high':float(np.quantile(v,.975)), 'valid_replicates':len(v)} if v else None for k,v in vals.items()}
