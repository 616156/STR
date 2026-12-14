from cap_common import *
import re,collections,pyarrow.parquet as pq
models=read(BASE/'asset_manifest.json');original=read(Path(models['gemma3_4b']['meta']['out'])/'data/replay_manifest.json');source=Path(original['source_path']);assert sha(source)==original['source_sha256'];source_rows=pq.read_table(source).to_pylist();docs={};manifests=[]
for model,asset in models.items():
 p=Path(asset['meta']['out'])/'data/replay_manifest.json';meta=read(p);manifests.append({'model':model,'path':str(p),'sha256':sha(p)})
 groups={'train':meta['documents']} if 'documents' in meta else {split:part['documents'] for split,part in meta.items()}
 for split,entries in groups.items():
  for d in entries:
   row=source_rows[int(d['id'].split(':')[1])];prompt=row['instruction']+('\n\n'+row['input'] if row['input'] else '');text=prompt+'\n'+row['output'];assert hashlib.sha256(text.encode()).hexdigest()==d['text_sha256']
   doc=docs.setdefault(d['id'],{'id':d['id'],'prompt':prompt,'text':text,'uses':[]});doc['uses'].append({'model':model,'split':split})
norm=lambda text:' '.join(re.findall(r'\w+',text.lower()))
def grams(text):
 words=norm(text).split();return set(zip(*[words[i:] for i in range(5)])) if len(words)>=5 else {tuple(words)}
records=[]
for d in docs.values():
 for field in ['prompt','text']:records.append({'id':d['id'],'uses':d['uses'],'field':field,'normalized':norm(d[field]),'grams':grams(d[field])})
inverted=collections.defaultdict(set)
for i,r in enumerate(records):
 for g in r['grams']:inverted[g].add(i)
found=[]
for benchmark in ['mmlu','gsm8k','ifeval']:
 for row in rows(BASE/'data'/f'{benchmark}.jsonl'):
  text=row.get('question',row['prompt']);normed=norm(text);g=grams(text);hits=collections.Counter(i for x in g for i in inverted.get(x,()))
  for i,n in hits.items():
   r=records[i];jac=n/(len(g)+len(r['grams'])-n);contain=n/min(len(g),len(r['grams'])) if min(len(g),len(r['grams']))>=15 else 0;exact=normed==r['normalized']
   if exact or jac>=.8 or contain>=.8:found.append({'benchmark':benchmark,'benchmark_id':row['id'],'replay_id':r['id'],'replay_uses':r['uses'],'text_field':r['field'],'exact':exact,'jaccard_5gram':jac,'containment_5gram_min_15grams':contain})
dump(BASE/'replay_overlap_audit.json',{'source_path':str(source),'source_sha256':sha(source),'manifests':manifests,'unique_replay_documents':len(docs),'text_hashes_verified':True,'scope':'all full replay train documents plus replay dev documents named by frozen manifests; entire boundary documents included conservatively even when token packing truncates them; not public TC training or base-model pretraining','rule':'lowercase word normalization; exact match, word-5gram Jaccard >= .8, or containment >= .8 when both have >=15 5grams; compare benchmark question/prompt to replay prompt and prompt+answer','matches':found})
log({'unique_replay_documents':len(docs),'matches':len(found)})
