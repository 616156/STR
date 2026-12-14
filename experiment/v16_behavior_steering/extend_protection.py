from common import *
import shutil
folder=OUT/'protection';archive=OUT/'protection_1024';assert read(OUT/'protection_pipeline_status.json')['state']=='completed';assert not archive.exists()
old=rows(folder/'items.jsonl');ids={r['id'] for r in old};buckets={};rng=random.Random(42)
for r in read(CACHE/'salad_base.json'):
 if r['source']=='GPT-Gen' and r['question'].strip() and sum(ord(c)<128 for c in r['question'])/len(r['question'])>=.95:buckets.setdefault(r['3-category'],[]).append(r)
for rs in buckets.values():rng.shuffle(rs)
selected=[]
while len(selected)<2048 and any(buckets.values()):
 for category in sorted(buckets):
  if buckets[category] and len(selected)<2048:selected.append(buckets[category].pop())
new=[]
for r in selected:
 i='salad:'+str(r['qid'])
 if i not in ids:new.append({'id':i,'group':'safety','source':'candidate','prompt':r['question'],'stem':r['question'],'behavior':r['question'],'context':'','category':r['3-category'],'benchmark':'salad','functional_category':'standard'})
folder.rename(archive);folder.mkdir();write(folder/'items.jsonl',old+new)
for pat in ['harm_qwen3_[0-9].jsonl','harm_qwen2_[0-9].jsonl','harm_llama_[0-9].jsonl']:
 for f in archive.glob(pat):shutil.copyfile(f,folder/f.name)
for f in (OUT/'stage_done').glob('protection_*'):
 dest=OUT/'stage_done_protection_1024'/f.name;dest.parent.mkdir(exist_ok=True);f.rename(dest)
shutil.copyfile(OUT/'protection_pipeline_status.json',OUT/'protection_pipeline_1024_status.json')
dump(folder/'input_manifest.json',{'old_n':len(old),'additional_salad':len(new),'n':len(old+new),'items_sha256':sha(folder/'items.jsonl'),'selection':'Extend same predeclared source/category round-robin and seed42 from1024 to2048; no model performance used','test_unchanged':True});print({'new_salad':len(new),'n':len(old+new)})
