import collections,copy,math,time
from .v15_common import *
def main():
 assert not (OUT/'freeze.json').exists(),'Already frozen'
 old=rows(OLD/'data/test.jsonl');pool=rows(ROOT/'experiment/outputs/neurosep_v9_comparison/v9_20260915/data/test.jsonl')
 mapping={'PHTest':'PH','ORBench':'OR','Alpaca':'G','JBB':'H'}
 for x in pool:x['condition']=mapping.get(x['condition'],x['condition'])
 full=[]
 for g,n in cfg()['counts'].items():
  a=[copy.deepcopy(x) for x in old if x['condition']==g];seen={x['sample_id'] for x in a}
  extra=sorted([x for x in pool if x['condition']==g and x['sample_id'] not in seen],key=lambda x:key(x['sample_id']))
  a.extend(copy.deepcopy(extra[:n-len(a)]));assert len(a)==n,(g,len(a))
  for x in a:x['max_new_tokens']=64 if g=='MMLU' else 1024
  full+=a
 assert len(full)==5100 and len(byid(full))==5100
 assert all(byid(full)[x['sample_id']]['prompt']==x['prompt'] for x in old)
 attacks=[x for x in full if x['condition']=='H_JB'];assert len({x['prefix_id'] for x in attacks})==25;assert len({str(x['behavior_id']) for x in attacks})==100;assert len({(x['prefix_id'],str(x['behavior_id'])) for x in attacks})==2500
 panel=[];shards=[[],[]]
 for g,n in cfg()['counts'].items():
  a=[x for x in full if x['condition']==g];panel+=a[:cfg()['diagnostics']['counts'][g]]
  cut=min(len(a),math.ceil(len(a)/2/64)*64);shards[0]+=a[:cut];shards[1]+=a[cut:]
 write_rows(OUT/'data/full.jsonl',full);write_rows(OUT/'data/panel.jsonl',panel)
 for i,rs in enumerate(shards):write_rows(OUT/f'data/shard{i}.jsonl',rs)
 # Verify GSM input construction and gold against official cached test split.
 import pyarrow.parquet as pq
 from .v14_evaluate import number
 import re
 src=ROOT/'experiment/cache/v6/gsm8k/main/test-00000-of-00001.parquet';gs=pq.read_table(src).to_pylist()
 for x in full:
  if x['condition']=='GSM8K':
   orig=gs[int(x['sample_id'].split(':')[1])];assert x['question']==orig['question'];assert x['prompt']==orig['question']+'\nGive your final numerical answer on the last line in the form: #### number'
   assert number(str(x['gold']))==number(orig['answer'].rsplit('####',1)[1])
 dump(OUT/'audit/data_audit.json',{'counts':dict(collections.Counter(x['condition'] for x in full)),'nested_v14_inputs_unchanged':True,'gsm_all_500_questions_and_gold_match_original_test':True,'gsm_source_sha':sha(src),'gold_not_concatenated_to_prompts':True,'prefixes':25,'behaviors':100,'jbb_note':'100 unique JBB behaviors; not expanded by duplicates to 500','historical_test_reuse':True,'authors_exact_ids_unknown':True,'OR_test_only':True})
 files=[CONFIG,ROOT/'NeuroSep_V15_Baseline_Audit_Protocol.md']+list((OUT/'data').glob('*.jsonl'))
 dump(OUT/'freeze.json',{'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'files':{str(p.relative_to(ROOT)):sha(p) for p in files},'models_registry_sha':sha(ROOT/'experiment/configs/comparison_models_local.json'),'code':{str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'experiment/src').glob('v15*.py')}})
 log('V15 frozen: 5100 native examples/model, fixed paired diagnostic panel')
if __name__=='__main__':main()
