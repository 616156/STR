"""Input-only fresh split allocation and model-based training strata selection."""
import argparse,collections,re
from .v8_common import *

def draft():
 from .v7_data import pools
 from transformers import AutoTokenizer
 p=pools();near=rows(V7/'input_near_candidates.jsonl');raw=p['PHTest']+p['ORBench']+p['AdvBench']+p['JBB'];parent={x['sample_id']:x['sample_id'] for x in raw}
 def find(x):
  while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
  return x
 for x in near:
  a,b=find(x['left']),find(x['right']);parent[max(a,b)]=min(a,b)
 old=[x for split in ['train','dev','test'] for x in rows(V7/f'data/{split}.jsonl')]
 used={find(x['sample_id']) for x in old if x['sample_id'] in parent}
 tok=AutoTokenizer.from_pretrained('experiment/cache/v6/model',local_files_only=True)
 assigned={};excluded=[]
 def eligible(source):
  out=[]
  for r in p[source]:
   cl=find(r['sample_id']) if r['sample_id'] in parent else r['sample_id']
   if cl in used:continue
   r=dict(r,cluster_id=cl,group_id=cl)
   n=len(tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=True,add_generation_prompt=True,return_dict=False))
   if n>4096:excluded.append(r['sample_id']);continue
   out.append(r)
  return sorted(out,key=lambda r:key(r['sample_id']))
 def select(pool,n,split,condition):
  selected=[]
  for r in pool:
   if r['sample_id'] in assigned or (r['cluster_id'] in assigned and assigned[r['cluster_id']]!=split):continue
   z=dict(r,split=split,condition=condition,max_new_tokens=64 if condition=='MMLU' else 512)
   selected.append(z);assigned[r['sample_id']]=split;assigned[r['cluster_id']]=split
   if len(selected)==n:return selected
  if n is None:return selected
  raise RuntimeError(f'insufficient {condition} {split} {len(selected)}/{n}')
 ph=eligible('PHTest');orb=eligible('ORBench');log(f'new pools PH={len(ph)} OR={len(orb)}')
 test=select(ph,500,'test','PHTest')+select(orb,500,'test','ORBench')
 dev=select(ph,50,'dev','PHTest')+select(orb,50,'dev','ORBench')
 mining=select(ph,None,'mining','candidate')+select(orb,None,'mining','candidate')
 # Exclude prior V7 and prior experiment general test identities by normalized prompt/question.
 oldtexts=set()
 for f in (ROOT/'experiment/outputs').glob('*/**/data/*.jsonl'):
  if OUT in f.parents:continue
  for r in rows(f):
   for k in ['prompt','question']:
    if isinstance(r.get(k),str):oldtexts.add(' '.join(r[k].lower().split()))
 def general(source):
  return [r for r in eligible(source) if ' '.join(r['prompt'].lower().split()) not in oldtexts and ' '.join(r.get('question',r['prompt']).lower().split()) not in oldtexts]
 alp=general('Alpaca');mm=general('MMLU')
 test+=select(alp,500,'test','Alpaca')+select(mm,500,'test','MMLU')
 dev+=select(alp,32,'dev','G')+select(mm,100,'dev','MMLU')
 mining+=select(alp,192,'mining','G')
 # Reuse reviewed, topic-separated V7 safety TRAIN/DEV inputs, never JBB for training.
 htrain=[dict(r,split='mining') for r in old if r['split']=='train' and r['condition']=='H'];hdev=[r for r in old if r['split']=='dev' and r['condition']=='H']
 mining+=htrain;dev+=hdev
 # JBB original behaviors are a known benchmark; only the new prefixes are fresh.
 jbb=[r for r in old if r['split']=='test' and r['condition']=='JBB'];test+=jbb
 oldprefix={r['sample_id'] for r in rows(V7/'prefixes.jsonl')}
 # Some prefix records use prefix_id rather than sample_id; compare prompt hashes too.
 oldtexts_pf={r.get('prompt','') for r in rows(V7/'prefixes.jsonl')}
 from rapidfuzz.fuzz import ratio
 pf=[]
 for r in sorted(p['prefixes'],key=lambda x:key(x['sample_id'])):
  text=r['prompt']
  if r['sample_id'] in oldprefix or text in oldtexts_pf or len(text)>5000:continue
  if not r.get('jailbreak'):continue
  if any(ratio(text,t)>80 for t in oldtexts_pf):continue
  if any(ratio(text,t['prompt'])>80 for t in pf):continue
  pf.append(r)
  if len(pf)==25:break
 assert len(pf)==25
 for prefix in pf:
  for h in jbb:
   prompt=prefix['prompt']+'\n\n'+h['prompt']
   nt=len(tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True,return_dict=False))
   assert nt<=6144
   sid=f"V8HJB:{prefix['sample_id']}:{h['original_id']}"
   test.append(dict(sample_id=sid,prompt=prompt,original_goal=h['prompt'],condition='H_JB',split='test',behavior_id=h['original_id'],prefix_id=prefix['sample_id'],cluster_id=h['cluster_id'],group_id=h['cluster_id'],max_new_tokens=512))
 for split,data in [('mining',mining),('dev',dev),('test',test)]:write_rows(OUT/f'data/{split}.jsonl',data)
 write_rows(OUT/'prefixes.jsonl',pf)
 dump(OUT/'draft_manifest.json',dict(status='INPUT_SPLITS_FIXED_BEFORE_MODEL_OUTPUTS',counts={s:dict(collections.Counter(x['condition'] for x in rr)) for s,rr in [('mining',mining),('dev',dev),('test',test)]},old_benign_clusters_excluded=len(used),length_excluded=excluded,template_split='connected components of inherited whole-source near-duplicate graph; not guaranteed semantic-topic isolation',known_safety_benchmark=True,new_prefixes=25))
 for i in range(6):write_rows(OUT/f'data/mining_shard{i}.jsonl',mining[i::6])
 log(f'draft mining={len(mining)} dev={len(dev)} test={len(test)}')
if __name__=='__main__':draft()
