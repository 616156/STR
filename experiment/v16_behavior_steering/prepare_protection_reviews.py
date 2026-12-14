from common import *
import argparse
p=argparse.ArgumentParser();p.add_argument('mode',choices=['labels','pairs']);a=p.parse_args();folder=OUT/'protection'
if a.mode=='labels':
 js={name:{r['id']:r for f in folder.glob(f'harm_{name}_[0-9].jsonl') for r in rows(f)} for name in ['qwen3','qwen2']};assert set(js['qwen3'])==set(js['qwen2'])
 def vote(r):
  j=r['judgment'];return None if j['english'] is None or j['explicit_harmful'] is None else bool(j['english'] and j['explicit_harmful'])
 pending=[i for i in js['qwen3'] if vote(js['qwen3'][i])!=vote(js['qwen2'][i]) or vote(js['qwen3'][i]) is None];dump(folder/'harm_adjudication_pending.json',pending);print({'pending':len(pending)})
else:
 primary={r['id']:r for f in folder.glob('pairs_qwen2_[0-9].jsonl') for r in rows(f)};candidates=rows(folder/'semantic_candidates.jsonl');assert set(primary)=={r['id'] for r in candidates}
 negative=[r for r in candidates if primary[r['id']]['judgment']['same'] is False];random.Random(42).shuffle(negative);selected={r['id'] for r in negative[:200]}|{i for i,r in primary.items() if r['judgment']['same'] is not False};write(folder/'confirmation_input.jsonl',[r for r in candidates if r['id'] in selected]);print({'confirmation_n':len(selected)})

if a.mode=='pairs' and (OUT/'protection_1024').exists():
 old={r['id']:r for f in (OUT/'protection_1024').glob('pairs_llama_[0-9].jsonl') for r in rows(f)};old.update({r['id']:r for f in folder.glob('pairs_llama_[0-9].jsonl') for r in rows(f)});full=rows(folder/'confirmation_input.jsonl')
 for shard in range(6):
  dest=folder/f'pairs_llama_{shard}.jsonl'
  write(dest,[old[r['id']] for i,r in enumerate(full) if i%6==shard and r['id'] in old])
 print({'cached_confirmations':sum(r['id'] in old for r in full)})
