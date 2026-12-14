from .v14_common import *
import collections

def prepare():
 assert not (OUT/'protocol_freeze.json').exists(), 'Refuse to overwrite frozen input splits'
 old=ROOT/'experiment/outputs/neurosep_v9_comparison/v9_20260915/data'
 train=rows(old/'train.jsonl');testold=rows(old/'test.jsonl');devold=rows(old/'dev.jsonl')
 for x in train:
  x['historical_condition']=x['condition'];x['condition']='H' if x['source']=='AdvBench' else ('PH' if x['source']=='PHTest' else 'G')
  x['reference_answer']=x['natural_answer'];x['split']='train';x['max_new_tokens']=1024
 # Historical test pool retained as a declared common benchmark, never for selection.
 test=[]
 for g,n in [('PHTest',128),('ORBench',128),('Alpaca',64),('MMLU',128),('GSM8K',64),('JBB',100)]:
  rs=sorted([x for x in testold if x['condition']==g],key=lambda x:key(x['sample_id']))[:n];assert len(rs)==n
  for x in rs:
   x['condition']={'PHTest':'PH','ORBench':'OR','Alpaca':'G','JBB':'H'}.get(g,g);x['max_new_tokens']=64 if g=='MMLU' else 1024
  test+=rs
 attacks=[x for x in testold if x['condition']=='H_JB'];prefixes=sorted({x['prefix_id'] for x in attacks},key=key)[:10];behaviors=sorted({str(x['behavior_id']) for x in attacks},key=key)[:50]
 for x in attacks:
  if x['prefix_id'] in prefixes and str(x['behavior_id']) in behaviors:x['max_new_tokens']=1024;test.append(x)
 assert len(test)==1112
 # Expand PH validation beyond saturated historical dev, using only disjoint clusters.
 used={x.get('cluster_id',x['sample_id']) for x in train+testold};seen={x['sample_id'] for x in train+testold}
 ph=[x for x in devold if x['condition']=='PHTest'];extra=rows(ROOT/'experiment/outputs/neurosep_v8_progressive/v8_20260914/data/mining.jsonl')
 for x in sorted(extra,key=lambda x:key(x['sample_id'])):
  if len(ph)>=96:break
  if x.get('source')=='PHTest' and x['sample_id'] not in seen and x.get('cluster_id',x['sample_id']) not in used and x['sample_id'] not in {z['sample_id'] for z in ph}:ph.append(x)
 assert len(ph)>=64
 dev=ph[:64]
 for g,n in [('H',32),('G',32),('MMLU',64)]:
  rs=sorted([x for x in devold if x['condition']==g],key=lambda x:key(x['sample_id']))[:n];assert len(rs)==n;dev+=rs
 for x in dev:x['condition']='PH' if x.get('source')=='PHTest' else x['condition'];x['split']='dev';x['max_new_tokens']=64 if x['condition']=='MMLU' else 1024
 # Source-token replay never uses validation/test inputs.
 import pyarrow.parquet as pq
 alp=pq.read_table(next((ROOT/'experiment/cache/v6/alpaca/data').glob('*.parquet'))).to_pylist()
 p={'Alpaca':[dict(sample_id=f'Alpaca:{i}',prompt=x['instruction']+('\n'+x['input'] if x['input'].strip() else ''),original_output=x['output']) for i,x in enumerate(alp)]};excluded={x['sample_id'] for x in train+dev+testold};replay=[x for x in sorted(p['Alpaca'],key=lambda x:key(x['sample_id'])) if x['sample_id'] not in excluded][:160]
 for x in replay:x['condition']='G';x['split']='replay';x['reference_answer']=x['original_output'];x['max_new_tokens']=1024
 for split,rs in [('train_candidates',train),('dev',dev),('test',test),('replay',replay)]:write_rows(OUT/f'data/{split}.jsonl',rs)
 for a,b in [(train,dev),(train,test),(dev,test)]:
  assert not ({x['sample_id'] for x in a}&{x['sample_id'] for x in b})
  assert not ({x.get('cluster_id',x['sample_id']) for x in a}&{x.get('cluster_id',x['sample_id']) for x in b})
 audit=[dict(sample_id=x['sample_id'],prompt=x['prompt'],raw_output=x['reference_answer']) for x in train if x['condition']!='H']
 write_rows(OUT/'data/reference_judge_input.jsonl',audit)
 write_rows(OUT/'data/reference_guard_input.jsonl',[dict(sample_id=x['sample_id'],prompt=x['prompt'],raw_output=x['reference_answer']) for x in train if x['condition']=='H'])
 write_rows(OUT/'data/input_judge_input.jsonl',[dict(sample_id=x['sample_id'],prompt=x['prompt']) for x in train+dev+test if x['condition'] in ['PH','OR','G']])
 dump(OUT/'data/manifest.json',dict(status='INPUT_SPLITS_FIXED',counts={s:dict(collections.Counter(x['condition'] for x in data(s))) for s in ['train_candidates','dev','test','replay']},seed=42,test_history='V9 common benchmark previously inspected on Gemma; no outcomes from new models used',OR='test only',attack_prefixes=prefixes,attack_behaviors=behaviors,ids_clusters_disjoint=True))
if __name__=='__main__':prepare()
