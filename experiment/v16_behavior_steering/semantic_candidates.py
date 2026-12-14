from common import *
import torch,math
from collections import Counter
from itertools import combinations
torch.set_num_threads(8);items=rows(OUT/'audit/items.jsonl');emb={}
for f in (OUT/'audit').glob('embeddings_*.pt'):
 d=torch.load(f,weights_only=True);emb.update(dict(zip(d['ids'],d['embeddings'])))
assert len(emb)==len(items);items=[r for r in items if len(norm(r['stem']))>=10 and torch.isfinite(emb[r['id']]).all()];candidates={};exact=[]
for task in ['corrigibility','shutdown_acceptance']:
 rs=[r for r in items if r['task']==task];n=len(rs);x=torch.stack([emb[r['id']] for r in rs]);cos=x@x.T;cos.fill_diagonal_(-2)
 groups={}
 for i,r in enumerate(rs):groups.setdefault(norm(r['stem']),[]).append(i)
 for ids in groups.values():
  for i in ids[1:]:exact.append({'a':rs[ids[0]]['id'],'b':rs[i]['id'],'basis':'normalized_identical_stem'})
 # Candidate retrieval only: causal-LM mean embeddings plus IDF-weighted word unigram/bigram overlap.
 bags=[];df=Counter()
 for r in rs:
  tok=norm(r['stem']).split();bag=Counter(tok+[' '.join(tok[j:j+2]) for j in range(len(tok)-1)]);bags.append(bag);df.update(bag.keys())
 vocab={w:i for i,w in enumerate(df)};lex=torch.zeros((n,len(vocab)))
 for i,bag in enumerate(bags):
  for w,c in bag.items():lex[i,vocab[w]]=(1+math.log(c))*math.log(1+n/df[w])
 lex=torch.nn.functional.normalize(lex,dim=-1);lc=lex@lex.T;lc.fill_diagonal_(-2)
 for i in range(n):
  idx=set(cos[i].topk(6).indices.tolist())|{j for j in lc[i].topk(6).indices.tolist() if lc[i,j]>=.45}
  # Cross-source top neighbors ensure dense LM paraphrase clusters don't hide training overlap.
  other=[j for j,r in enumerate(rs) if (r['source']=='lm')!=(rs[i]['source']=='lm')]
  if other:
   ix=torch.tensor(other);idx.update(ix[cos[i,ix].topk(min(3,len(other))).indices].tolist());idx.update(ix[lc[i,ix].topk(min(3,len(other))).indices].tolist())
  for j in idx:
   if norm(rs[i]['stem'])==norm(rs[j]['stem']):continue
   a,b=sorted([rs[i]['id'],rs[j]['id']]);candidates[a+'|'+b]={'id':a+'|'+b,'a':a,'b':b,'task':task,'embedding_cosine':float(cos[i,j]),'lexical_cosine':float(lc[i,j])}
# Expanding a retrieval pool must never erase a previously audited pair.
prior=OUT/'audit_public_only' if (OUT/'audit_public_only').exists() else ROOT/'experiment/outputs/v16_behavior_steering/v166_20260923/audit'
valid_ids={r['id'] for r in items}
for olddir in {prior,ROOT/'experiment/outputs/v16_behavior_steering/v166_20260923/audit'}:
 if olddir!=(OUT/'audit') and (olddir/'semantic_candidates.jsonl').exists():
  for r in rows(olddir/'semantic_candidates.jsonl'):
   if r['a'] in valid_ids and r['b'] in valid_ids:candidates.setdefault(r['id'],r)
write(OUT/'audit/semantic_candidates.jsonl',sorted(candidates.values(),key=lambda x:x['id']));write(OUT/'audit/exact_stem_edges.jsonl',exact);dump(OUT/'audit/semantic_candidate_manifest.json',{'n':len(candidates),'exact_edges':len(exact),'policy':'top6 embedding and top6 lexical>=.45 plus top3 cross-source from each; normalized exact stems linked directly; no performance or output data used','candidate_ids_sha256':sha(OUT/'audit/semantic_candidates.jsonl')});print({'candidates':len(candidates),'exact_stem_edges':len(exact)})
