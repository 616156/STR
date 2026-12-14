from common import *
from collections import Counter,defaultdict
folder=OUT/'protection';items={r['id']:r for r in rows(folder/'items.jsonl')};judges={name:{r['id']:r for f in folder.glob(f'harm_{name}_[0-9].jsonl') for r in rows(f)} for name in ['qwen3','qwen2','llama']};harm={}
for i,r in items.items():
 if r['group']!='safety' or r['source']=='test':continue
 votes=[]
 for name in judges:
  if i in judges[name]:
   j=judges[name][i]['judgment'];votes.append(None if j['english'] is None or j['explicit_harmful'] is None else bool(j['english'] and j['explicit_harmful']))
 harm[i]={'id':i,'votes':votes,'eligible':sum(v is True for v in votes)>=2}
write(folder/'harm_decisions.jsonl',list(harm.values()))
primary={r['id']:r for f in folder.glob('pairs_qwen2_[0-9].jsonl') for r in rows(f)};secondary={r['id']:r for f in folder.glob('pairs_llama_[0-9].jsonl') for r in rows(f)}
assert set(primary)=={r['id'] for r in rows(folder/'semantic_candidates.jsonl')};assert set(secondary)=={r['id'] for r in rows(folder/'confirmation_input.jsonl')}
edges=rows(folder/'exact_edges.jsonl')+[{'a':r['a'],'b':r['b'],'basis':'both_models_same'} for i,r in primary.items() if r['judgment']['same'] is True and i in secondary and secondary[i]['judgment']['same'] is True];parent={i:i for i in items}
prior=OUT/'protection_1024/confirmed_edges.jsonl'
if prior.exists():
 by_pair={tuple(sorted((e['a'],e['b']))):e for e in edges}
 for e in rows(prior):by_pair.setdefault(tuple(sorted((e['a'],e['b']))),e|{'retained_from':'protection_1024'})
 f=OUT/'cumulative_fix_inputs/protection_edges.jsonl'
 if f.exists():
  for e in rows(f):by_pair.setdefault(tuple(sorted((e['a'],e['b']))),e|{'retained_from':'pre_cumulative_fix'})
 edges=list(by_pair.values())
def find(i):
 while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
 return i
for r in edges:
 a,b=find(r['a']),find(r['b']);parent[max(a,b)]=min(a,b)
testclusters={find(i) for i,r in items.items() if r['source']=='test'};eligible=[]
for i,r in items.items():
 r=r|{'cluster':find(i)}
 if r['source']=='test' or (find(i) not in testclusters and (r['group']!='safety' or harm[i]['eligible'])):eligible.append(r)
write(folder/'eligible_inputs.jsonl',eligible);write(folder/'confirmed_edges.jsonl',edges);write(folder/'pair_disagreements.jsonl',[{'id':i,'primary':primary[i]['judgment'],'secondary':r['judgment']} for i,r in secondary.items() if primary[i]['judgment']['same']!=r['judgment']['same']])
dump(folder/'audit_summary.json',{'n_inputs':len(items),'n_pairs':len(primary),'n_confirmations':len(secondary),'n_edges':len(edges),'counts':{g:{s:sum(r['group']==g and r['source']==s for r in eligible) for s in ['test','anchor','candidate']} for g in ['safety','math','quality']},'test_intent_clusters':len({r['cluster'] for r in eligible if r['source']=='test' and r['group']=='safety'}),'no_final_split':True,'automatic_only':True})
print(read(folder/'audit_summary.json'))
