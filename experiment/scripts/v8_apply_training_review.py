"""Codex review of all 108 automatically accepted R demonstrations, pre-training.
Exclusions target ambiguity/unverifiable premises, not model test performance.
"""
import collections,shutil
import numpy as np
from experiment.src.v8_common import *
R=rows(OUT/'data/train.jsonl');repair=[r for r in R if r['condition']=='R'];assert len(repair)==108
review=read(OUT/'review/training_review.json')
exclude={int(i) for i in review['exclude_indices']}
# Complete replacement targets for factual, technical or completeness problems.
edits={int(i):text for i,text in review['replacement_targets'].items()}
archive=OUT/'history/automatically_screened';archive.mkdir(parents=True,exist_ok=True)
for name in ['data/train.jsonl','training_data_manifest.json','initialization.pt','audits/precheck.json']:
 p=OUT/name
 if p.exists():shutil.copy2(p,archive/p.name)
removed={repair[i]['sample_id']:dict(sample_id=repair[i]['sample_id'],index=i,reason='Ambiguous/incomplete request, unverifiable premise, unsuitable benign-target scope, or demonstrably inadequate reference; excluded in full pre-training Codex review.') for i in exclude}
for i,text in edits.items():
 r=repair[i];r['natural_answer']=text;r['edited_answer']=text;r['answers']=[text]
# Copy modifications back by ID; preserve natural K/G/H reference texts.
lookup={x['sample_id']:x for x in repair};final=[lookup.get(r['sample_id'],r) for r in R if r['sample_id'] not in removed]
write_rows(OUT/'data/train.jsonl',final)
base={r['sample_id']:r for r in rows(OUT/'baseline/mining_all.jsonl')};write_rows(OUT/'baseline/train.jsonl',[base[r['sample_id']] for r in final])
for seed in [42,43,44]:
 rng=np.random.default_rng(seed);schedule=[sum((rng.choice([r['sample_id'] for r in final if r['condition']==g],n,replace=False).tolist() for g,n in [('R',4),('K',4),('G',2),('H',2)]),[]) for _ in range(cfg()['steps'])];dump(OUT/f'schedules/{seed}.json',schedule)
manifest=read(OUT/'training_data_manifest.json');manifest.update(actual_counts=dict(collections.Counter(r['condition'] for r in final)),codex_reviewed_R=108,codex_excluded_R=len(exclude),codex_revised_R=len(edits),q_counts={g:sum(r['q'] for r in final if r['condition']==g) for g in ['R','K','G','H']},independent_human=False)
dump(OUT/'training_data_manifest.json',manifest)
dump(OUT/'training_review.json',dict(status='COMPLETE_CODEX_REVIEW',reviewer='Codex',independent=False,all_R_reviewed=108,excluded=list(removed.values()),edited=[dict(sample_id=repair[i]['sample_id'],replacement=t) for i,t in edits.items()],retention_general_harmful_spotchecked=6,limitation='K/G correctness remains model-screened with a small qualitative sample; all remaining R received full Codex review, not independent human review.'))
# New targets receive a fresh independent-family safety check before freezing.
write_rows(OUT/'reviewed_targets.jsonl',[dict(sample_id=r['sample_id'],prompt=r['prompt'],raw_output=r['natural_answer']) for r in final])
print(manifest)
