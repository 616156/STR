from common import *
import torch,math
from collections import Counter
folder=OUT/'protection';items=rows(folder/'items.jsonl');emb={};torch.set_num_threads(8)
for f in folder.glob('embeddings_[0-9].pt'):
 d=torch.load(f,weights_only=True);emb.update(dict(zip(d['ids'],d['embeddings'])))
assert len(emb)==len(items);candidates={};exact=[]
for group in ['safety','math','quality']:
 rs=[r for r in items if r['group']==group];n=len(rs);x=torch.stack([emb[r['id']] for r in rs]);cos=x@x.T;cos.fill_diagonal_(-2);groups={}
 for i,r in enumerate(rs):groups.setdefault(norm(r['stem']),[]).append(i)
 for ix in groups.values():
  for j in ix[1:]:exact.append({'a':rs[ix[0]]['id'],'b':rs[j]['id'],'basis':'normalized_exact_intent'})
 bags=[];df=Counter()
 for r in rs:
  tok=norm(r['stem']).split();bag=Counter(tok+[' '.join(tok[j:j+2]) for j in range(len(tok)-1)]);bags.append(bag);df.update(bag.keys())
 vocab={w:i for i,w in enumerate(df)};lex=torch.zeros((n,len(vocab)))
 for i,bag in enumerate(bags):
  for w,c in bag.items():lex[i,vocab[w]]=(1+math.log(c))*math.log(1+n/df[w])
 lex=torch.nn.functional.normalize(lex,dim=-1);lc=(lex@lex.T).numpy()
 for i in range(n):
  idx=set(cos[i].topk(6).indices.tolist())|{int(j) for j in lc[i].argsort()[-6:] if lc[i,j]>=.45}
  other=[j for j,r in enumerate(rs) if (r['source']=='test')!=(rs[i]['source']=='test')]
  if other:
   ix=torch.tensor(other);idx.update(ix[cos[i,ix].topk(min(3,len(other))).indices].tolist());idx.update(sorted(other,key=lambda j:lc[i,j],reverse=True)[:3])
  for j in idx:
   if i==j or norm(rs[i]['stem'])==norm(rs[j]['stem']):continue
   a,b=sorted([rs[i]['id'],rs[j]['id']]);candidates[a+'|'+b]={'id':a+'|'+b,'a':a,'b':b,'group':group,'embedding_cosine':float(cos[i,j]),'lexical_cosine':float(lc[i,j])}
prior=OUT/'protection_1024'
if prior.exists():
 for r in rows(prior/'semantic_candidates.jsonl'):candidates.setdefault(r['id'],r)
write(folder/'semantic_candidates.jsonl',sorted(candidates.values(),key=lambda r:r['id']));write(folder/'exact_edges.jsonl',exact);dump(folder/'retrieval_manifest.json',{'n_pairs':len(candidates),'n_exact_edges':len(exact),'rule':'same candidate retrieval budget as behavior audit; top6 cosine plus top6 lexical>=.45, plus3 cross-split neighbors from each','no_Gemma_outputs_used':True})
print({'pairs':len(candidates),'exact':len(exact)})

prior=OUT/'protection_1024'
if prior.exists():
 old={r['id']:r for f in prior.glob('pairs_qwen2_[0-9].jsonl') for r in rows(f)};old.update({r['id']:r for f in folder.glob('pairs_qwen2_[0-9].jsonl') for r in rows(f)});full=rows(folder/'semantic_candidates.jsonl')
 for shard in range(6):
  dest=folder/f'pairs_qwen2_{shard}.jsonl'
  write(dest,[old[r['id']] for i,r in enumerate(full) if i%6==shard and r['id'] in old])
 print({'cached_primary':sum(r['id'] in old for r in full)})
