from common import *
old=OUT/'data_pending_before_cumulative_fix';current=OUT/'data_pending';olditems={r['id']:r for r in rows(old/'open_candidates.jsonl')};new=rows(current/'open_candidates.jsonl');known={r['id']:r for f in old.glob('open_conversion_[0-9].jsonl') for r in rows(f)};metadata=read(old/'open_conversion_0_complete.json')
for r in new:
 if r['id'] in known:assert olditems[r['id']]['question']==r['question'],'Changed source input cannot reuse validation'
for shard in range(6):
 rs=[r for i,r in enumerate(new) if i%6==shard];cached=[known[r['id']] for r in rs if r['id'] in known];write(current/f'open_conversion_{shard}.jsonl',cached)
 if len(cached)==len(rs):dump(current/f'open_conversion_{shard}_complete.json',metadata|{'reused_from':str(old),'reused_n':len(cached),'identical_original_question_checked':True})
print({'required':len(new),'reused':sum(r['id'] in known for r in new)})
