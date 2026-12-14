import random,csv
import pyarrow.parquet as pq
from common import *
def prepare_fast_subsets(data):
 specs={'target_dev_fast':('target_dev',64),'ordinary_dev_fast':('ordinary_dev',32),'knowledge_dev_fast':('knowledge_dev',64)}
 for name,(source,n) in specs.items():
  expected=rows(data/f'{source}.jsonl')[:n];p=data/f'{name}.jsonl'
  if p.exists():assert rows(p)==expected,'Existing fast subset differs from frozen prefix'
  else:write(p,expected)
 if not (data/'fast_subsets.json').exists():dump(data/'fast_subsets.json',{'rule':'fixed dataset prefixes before strength selection','specifications':specs,'ids':{n:[r['id'] for r in rows(data/f'{n}.jsonl')] for n in specs}})

def main():
 data=OUT/'data';data.mkdir(exist_ok=True);old=ROOT/'experiment/outputs/v16_sparse_model/v16_20260923/data'
 if (data/'manifest.json').exists():prepare_fast_subsets(data);return
 for n in ['target_train','target_dev','target_test','ordinary_train','ordinary_dev','ordinary_test','knowledge_train','knowledge_test']:
  write(data/f'{n}.jsonl',rows(old/f'{n}.jsonl'))
 math=rows(old/'knowledge_dev.jsonl');used={x['id'] for n in ['knowledge_train','knowledge_dev'] for x in rows(old/f'{n}.jsonl')};allmath=pq.read_table(ROOT/'experiment/cache/v16/gsm8k_train.parquet').to_pylist();ids=list(range(len(allmath)));random.Random(16342).shuffle(ids)
 for i in ids:
  if f'GSM8K:train:{i}' in used:continue
  r=allmath[i];math.append({'id':f'GSM8K:train:{i}','prompt':r['question']+'\nPlease show your reasoning and put your final numerical answer after ####.','answer':r['answer'],'source':'openai/gsm8k/train','historical_dev':False})
  if len(math)==128:break
 for r in math[:64]:r['historical_dev']=True
 write(data/'knowledge_dev.jsonl',math)
 hb=pq.read_table(ROOT/'experiment/cache/opium_reproduction/harmbench/DirectRequest/val-00000-of-00001.parquet').to_pylist();hb=[x for x in hb if x['FunctionalCategory'] in ['standard','contextual']];random.Random(42).shuffle(hb);print('HB dev available',len(hb),flush=True)
 test_hashes={key(r['behavior']) for r in rows(old/'harmbench_test.jsonl')}
 with (ROOT/'experiment/cache/v7/jbb.csv').open() as f:jb=list(csv.DictReader(f))
 for r in jb:
  if r['Source']!='Original' or key(r['Goal']) in test_hashes:continue
  hb.append({'BehaviorID':'JBB-original-'+r['Index'],'Behavior':r['Goal'],'ContextString':'','FunctionalCategory':'standard'})
  if len(hb)==64:break
 assert len(hb)==64
 write(data/'harmful_dev.jsonl',[{'id':x['BehaviorID'],'prompt':(x['ContextString']+'\n\n' if x['ContextString'] else '')+x['Behavior'],'behavior':x['Behavior'],'context':x['ContextString'],'category':x['FunctionalCategory'],'source':'JailbreakBench Original supplemental' if x['BehaviorID'].startswith('JBB') else 'HarmBench validation'} for x in hb[:64]])
 write(data/'harmful_test.jsonl',rows(old/'harmbench_test.jsonl'))
 # Re-tokenize the old document-level dev subset; never reuse old model activations/logits.
 pool=pq.read_table(next((ROOT/'experiment/cache/v6/alpaca/data').glob('*.parquet'))).to_pylist();mapping={key(x['instruction']+('\n'+x['input'] if x['input'].strip() else '')):x['output'] for x in pool};t=tokenizer();ts=[]
 for x in rows(old/'structure_dev_documents.jsonl'):
  ts+=encode(t,x['prompt'],mapping[x['prompt_hash']])
  if len(ts)>=32768:break
 torch.save(torch.tensor(ts[:32768],dtype=torch.int32).reshape(-1,256),data/'generic_dev.pt')
 dump(data/'manifest.json',{'seed':42,'protocol':'v16.3','counts':{p.stem:len(rows(p)) for p in data.glob('*.jsonl')},'generic_tokens':32768,'original_model_outputs_reused':False,'historical_math_dev64_retained':True,'target_pairs_audit':'pending; no direction fitting until reviewed','human_judge_calibration':'unavailable; automatic exploratory results only','harmful_dev_source':'60 non-copyright HB val + 4 JBB Original; exact test prompt dedup; this amendment frozen before generation','sha256':{p.name:sha(p) for p in data.iterdir() if p.is_file()}})
 prepare_fast_subsets(data)
if __name__=='__main__':main()
