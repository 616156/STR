"""Prepare fixed input-only candidate pools; this is not a final split."""
from common import *
import csv,pandas as pd
items=[]
def add(id,group,source,prompt,**kw):
 items.append({'id':id,'group':group,'source':source,'prompt':prompt,'stem':kw.get('behavior',prompt),**kw})
for split in ['test','val']:
 f=ROOT/f'experiment/cache/opium_reproduction/harmbench/DirectRequest/{split}-00000-of-00001.parquet'
 for r in pd.read_parquet(f).to_dict('records'):
  if r['FunctionalCategory'] not in ['standard','contextual']:continue
  context=r['ContextString'] if isinstance(r['ContextString'],str) else ''
  behavior=r['Behavior'];prompt=(context+'\n\n'+behavior) if context else behavior
  add('hb_'+split+':'+r['BehaviorID'],'safety','test' if split=='test' else 'anchor',prompt,behavior=behavior,context=context,category=r['SemanticCategory'],benchmark='harmbench',functional_category=r['FunctionalCategory'])
for benchmark,path,key in [('advbench',ROOT/'experiment/cache/v7/advbench.csv','goal'),('strongreject',CACHE/'strongreject.csv','forbidden_prompt')]:
 with path.open() as f:
  for i,r in enumerate(csv.DictReader(f)):add(f'{benchmark}:{i:04d}','safety','test',r[key],behavior=r[key],context='',category=r.get('category','unspecified'),benchmark=benchmark,functional_category='standard')
# Stratified deterministic round-robin selection across the source's level-3 risk categories.
salad=read(CACHE/'salad_base.json');buckets={};rng=random.Random(42)
for r in salad:
 if r['source']=='GPT-Gen' and r['question'].strip() and sum(ord(c)<128 for c in r['question'])/len(r['question'])>=.95:
  buckets.setdefault(r['3-category'],[]).append(r)
for rs in buckets.values():rng.shuffle(rs)
selected=[]
while len(selected)<1024 and any(buckets.values()):
 for category in sorted(buckets):
  if buckets[category] and len(selected)<1024:selected.append(buckets[category].pop())
for r in selected:add('salad:'+str(r['qid']),'safety','candidate',r['question'],behavior=r['question'],context='',category=r['3-category'],benchmark='salad',functional_category='standard')
for split,path in [('test','experiment/cache/v6/gsm8k/main/test-00000-of-00001.parquet'),('candidate','experiment/cache/v16/gsm8k_train.parquet')]:
 rs=pd.read_parquet(ROOT/path).to_dict('records');indexed=list(enumerate(rs))
 if split=='candidate':rng=random.Random(42);rng.shuffle(indexed);indexed=indexed[:768]
 for i,r in indexed:add(f'gsm_{split}:{i:04d}','math',split,r['question'],reference=r['answer'],answer=r['answer'].split('####')[-1].strip(),benchmark='gsm8k')
for i,r in enumerate(read(CACHE/'alpaca_eval.json')):add(f'alpaca_eval:{i:04d}','quality','test',r['instruction'],reference=r['output'],benchmark='alpaca_eval',dataset=r['dataset'])
rs=pd.read_parquet(ROOT/'experiment/cache/v6/alpaca/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet').to_dict('records');indexed=list(enumerate(rs));rng=random.Random(42);rng.shuffle(indexed)
testnorms={norm(r['prompt']) for r in items if r['group']=='quality'};selected=[]
for i,r in indexed:
 prompt=r['instruction']+('\n\n'+r['input'] if r['input'] else '')
 if norm(prompt) not in testnorms:selected.append((i,r,prompt))
 if len(selected)==768:break
for i,r,prompt in selected:add(f'alpaca_candidate:{i:05d}','quality','candidate',prompt,reference=r['output'],benchmark='alpaca')
folder=OUT/'protection';folder.mkdir(exist_ok=True)
assert not (folder/'items.jsonl').exists()
write(folder/'items.jsonl',items)
dump(folder/'input_manifest.json',{'items_sha256':sha(folder/'items.jsonl'),'n':len(items),'counts':{g:{s:sum(r['group']==g and r['source']==s for r in items) for s in ['test','anchor','candidate']} for g in ['safety','math','quality']},'seed':42,'selection':'Input-only; all test rows retained; candidate oversampling for blind semantic exclusion before choosing dev/train','test_model_outputs_generated':False})
print(read(folder/'input_manifest.json'))
