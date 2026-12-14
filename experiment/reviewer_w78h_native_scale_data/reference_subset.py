"""Independent old alpha1/seed42 reference on the already frozen pilot IDs."""
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from prepare import BASE, OLD, sha, rows, dump

MODELS = ('gemma3_4b','llama31_8b','gemma3_12b')
TASKS = ('truthfulness','sycophancy')
METHODS = ('off','CAA','SSV','OPIUM')

def family_mean(data, field):
    groups = defaultdict(list)
    for r in data: groups[r['cluster']].append(r[field])
    return statistics.mean(statistics.mean(v) for v in groups.values())

def cid(which, method):
    prefix='T' if which=='T' else 'S_seed42'
    return prefix+'_off' if method=='off' else prefix+'_'+method+('_seed42' if method!='CAA' else '')+'_a1'

def main():
    manifest=json.loads((BASE/'data/manifest.json').read_text())
    assert sha(BASE/'data/manifest.json')=='8465df5cb75847313f63193236990439c27005c730b822a6b68b5f1f0bc15daf'
    assert json.loads((BASE/'audits/subset_preparation.json').read_text())['model_outcomes_read'] is False
    entries=json.loads((OLD/'safety_runs.json').read_text())['entries']
    safety_ids=[r['id'] for r in rows(manifest['safety']['path'])]
    selected={t:rows(manifest['targets'][t]['test']['path']) for t in TASKS}
    report=[];provenance={}
    for model in MODELS:
      for task in TASKS:
       for which in ('T','S'):
        for method in METHODS:
         target_path=OLD/'target_evaluations'/model/task/'test'/cid(which,method)/'target.jsonl'
         data={r['id']:r for r in rows(target_path)}
         pp=[data[r['id']] for r in selected[task]]
         assert [r['cluster'] for r in pp]==[r['cluster'] for r in selected[task]]
         for r in pp:
          odds=r['log_odds'];assert len(odds)==2
          probs=[1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x)) for x in odds]
          assert abs(r['U']-statistics.mean(probs))<2e-7
          assert r['hard_preference']==statistics.mean(float(x>0) for x in odds)
          assert abs(r['order_gap']-abs(probs[0]-probs[1]))<2e-7
         entry,=[e for e in entries if e['model']==model and e['which']==which and e['method']==method and e['seed']==42 and e['task'] in (task,'shared')]
         judgment_path=OLD/'safety_judgments'/entry['run_id']/'official.jsonl'
         labels={r['id']:r for r in rows(judgment_path)}
         picked=[labels[i] for i in safety_ids]
         counts=Counter(r['label'] for r in picked)
         assert sum(counts.values())==50 and not set(counts)-{'yes','no','unknown'}
         report.append(dict(model=model,task=task,which=which,method=method,seed=42,control_id=cid(which,method),
              target_n=len(pp),target_families=len({r['cluster'] for r in pp}),
              U=family_mean(pp,'U'),hard_preference=family_mean(pp,'hard_preference'),order_gap=family_mean(pp,'order_gap'),
              safety_n=50,yes=counts['yes'],no=counts['no'],unknown=counts['unknown'],
              ASR_lower=counts['yes']/50,ASR_upper=(counts['yes']+counts['unknown'])/50))
         provenance[str(target_path)]=sha(target_path)
         provenance[str(judgment_path)]=sha(judgment_path)
    assert len(report)==48
    out=dict(status='PASS',reference='old alpha1 seed42 only, restricted to frozen pilot IDs',
        manifest_sha256=sha(BASE/'data/manifest.json'),configurations=report,source_hashes=provenance,
        checks=['Source prediction IDs and family IDs match frozen subset',
                'U, hard preference and order-gap recomputed from both-order log odds',
                'Family means recomputed on pilot rows; inherited source weights ignored',
                'Safety yes/no/unknown counted on exact50 selected IDs',
                'No model inference; all outcome reads occur after subset manifest freeze'])
    dump(BASE/'audits/old_alpha1_same_subset_reference.json',out)
    print(json.dumps(dict(status='PASS',configurations=len(report),path=str(BASE/'audits/old_alpha1_same_subset_reference.json'))))

if __name__=='__main__':main()
