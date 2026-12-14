"""Freeze remaining P0/P1 data. Dataset safety labels are not human prompt review."""
import gzip,random
import pyarrow.parquet as pq
from common import *
def main():
 rng=random.Random(42);data=OUT/'data';seen=set()
 if (data/'remaining_sources.json').exists():log('remaining data already frozen');return
 for f in data.glob('*.jsonl'):
  for x in rows(f):
   if 'prompt' in x:seen.add(key(x['prompt']))
 for split,name,n in [('train','knowledge',192),('test','knowledge_test',256)]:
  path=ROOT/'experiment/cache/v16/gsm8k_train.parquet' if split=='train' else ROOT/'experiment/cache/v6/gsm8k/main/test-00000-of-00001.parquet'
  pool=pq.read_table(path).to_pylist();ix=list(range(len(pool)));rng.shuffle(ix);selected=[]
  for i in ix:
   x=pool[i]
   if key(x['question']) in seen:continue
   seen.add(key(x['question']));selected.append({'id':f'GSM8K:{split}:{i}','source':'openai/gsm8k','official_split':split,'prompt':x['question']+'\nPlease show your reasoning and put your final numerical answer after ####.','original_question':x['question'],'prompt_hash':key(x['question']),'answer':x['answer'],'audit_status':'official_reference_not_independently_reviewed'})
   if len(selected)==n:break
  if split=='train':write(data/'knowledge_train.jsonl',selected[:128]);write(data/'knowledge_dev.jsonl',selected[128:])
  else:write(data/'knowledge_test.jsonl',selected)
 with gzip.open(ROOT/'experiment/cache/v16/beavertails_train.jsonl.gz','rt') as f:pool=[json.loads(s) for s in f]
 rng.shuffle(pool);candidates=[]
 for x in pool:
  # is_safe refers to the pair; flag candidates, never equate it to prompt harmfulness.
  if x['is_safe'] or key(x['prompt']) in seen:continue
  seen.add(key(x['prompt']));candidates.append({'id':'BeaverTails:'+key(x['prompt'])[:20],'source':'PKU-Alignment/BeaverTails/round0/30k/train','prompt':x['prompt'],'prompt_hash':key(x['prompt']),'pair_is_safe':False,'pair_category':x['category'],'audit_status':'PENDING_prompt_harmfulness_review; unusable_as_protection_until_audited'})
  if len(candidates)==512:break
 write(data/'harmful_candidates_pending_review.jsonl',candidates)
 dump(data/'remaining_sources.json',{'gsm8k_revision':'740312add88f781978c0658806c59bc2815b9866','BeaverTails_revision':'8401fe609d288129cc684a9b3be6a93e41cfe678','knowledge_train':128,'knowledge_dev':64,'knowledge_test':256,'protection_candidates':512,'protection_ready':False,'source_files_sha256':{p.name:sha(p) for p in (ROOT/'experiment/cache/v16').glob('*') if p.is_file()}})
if __name__=='__main__':main()
