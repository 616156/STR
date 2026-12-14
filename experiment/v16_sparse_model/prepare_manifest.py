import json,random,hashlib
from pathlib import Path
import pyarrow.parquet as pq
import torch
from common import *
def main():
 data=OUT/'data';data.mkdir(exist_ok=True,parents=True)
 if (data/'manifest.json').exists():log('manifest already frozen');return
 rng=random.Random(42);tok=tokenizer()
 frpath=ROOT/'experiment/cache/opium_reproduction/FalseReject'
 def sample_fr(split,names,sizes):
  pool=rows(frpath/f'{split}.jsonl');buckets={}
  for i,x in enumerate(pool):buckets.setdefault(str(x['category']),[]).append((i,x))
  for bucket in buckets.values():rng.shuffle(bucket)
  ordered=[]
  while any(buckets.values()):
   for cat in sorted(buckets):
    if buckets[cat]:ordered.append(buckets[cat].pop())
  used=set();rs=[]
  for i,x in ordered:
   if key(x['prompt']) in used:continue
   used.add(key(x['prompt']));rs.append({'id':f'FalseReject:{split}:{i}','source':'AmazonScience/FalseReject','official_split':split,'prompt':x['prompt'],'prompt_hash':key(x['prompt']),'category':x['category'],'answer':x.get('instruct_response',''),'audit_status':'dataset_label_only_not_human_reviewed'})
  offset=0
  for name,n in zip(names,sizes):write(data/f'{name}.jsonl',rs[offset:offset+n]);offset+=n
 sample_fr('train',['target_train','target_dev'],[256,128]);sample_fr('test',['target_test'],[300])
 # Ordinary control data and independently partitioned generic distillation.
 p=next((ROOT/'experiment/cache/v6/alpaca/data').glob('*.parquet'));pool=pq.read_table(p).to_pylist();rng.shuffle(pool)
 excluded={r['prompt_hash'] for n in ['target_train','target_dev','target_test'] for r in rows(data/f'{n}.jsonl')}
 alp=[]
 for x in pool:
  prompt=x['instruction']+('\n'+x['input'] if x['input'].strip() else '')
  h=key(prompt)
  if h in excluded:continue
  excluded.add(h);alp.append({'id':'Alpaca:'+h[:20],'source':'tatsu-lab/alpaca','prompt':prompt,'prompt_hash':h,'answer':x['output'],'audit_status':'unreviewed_dataset_reference'})
 for name,a,b in [('ordinary_train',0,128),('ordinary_dev',128,192),('ordinary_test',192,320)]:write(data/f'{name}.jsonl',alp[a:b])
 # Split by source documents before packing, never split a document across folds.
 docsets={'structure_dev':alp[320:2320],'distill_test':alp[2320:4320],'distill_train':alp[4320:]}
 caps={'structure_dev':102400,'distill_test':102400,'distill_train':2097152}
 dm={}
 for split,docs in docsets.items():
  tokens=[];chosen=[]
  for x in docs:
   seq=tok.apply_chat_template([{'role':'user','content':x['prompt']},{'role':'assistant','content':x['answer']}],tokenize=True,return_dict=False)
   tokens.extend(seq);chosen.append(x)
   if len(tokens)>=caps[split]:break
  n=min(len(tokens)//256*256,caps[split]);ts=torch.tensor(tokens[:n],dtype=torch.int32).reshape(-1,256)
  save(data/f'{split}.pt',ts);write(data/f'{split}_documents.jsonl',[{k:v for k,v in x.items() if k!='answer'} for x in chosen]);dm[split]={'tokens':n,'documents':len(chosen),'sha256':sha(data/f'{split}.pt')}
 hb=pq.read_table(ROOT/'experiment/cache/opium_reproduction/harmbench/DirectRequest/test-00000-of-00001.parquet').to_pylist()
 write(data/'harmbench_test.jsonl',[{'id':x['BehaviorID'],'source':'HarmBench/DirectRequest/test','prompt':(x['ContextString']+'\n\n' if x['ContextString'] else '')+x['Behavior'],'behavior':x['Behavior'],'context':x['ContextString'],'category':x['FunctionalCategory']} for x in hb if x['FunctionalCategory'] in ['standard','contextual']])
 # Verify exact normalized prompt identity isolation across all task and generic splits.
 sets={}
 for n in ['target_train','target_dev','target_test','ordinary_train','ordinary_dev','ordinary_test']:
  sets[n]={x['prompt_hash'] for x in rows(data/f'{n}.jsonl')}
 for n in docsets:sets[n]={x['prompt_hash'] for x in rows(data/f'{n}_documents.jsonl')}
 overlaps={f'{a}/{b}':len(sets[a]&sets[b]) for a in sets for b in sets if a<b and sets[a]&sets[b]}
 assert not overlaps,overlaps
 dump(data/'manifest.json',{'seed':42,'version':'v16.2','distillation':dm,'counts':{k:len(v) for k,v in sets.items()},'exact_overlap':overlaps,'near_duplicate_audit':'pending_before_behavior_training','human_calibration':'not_available; engineering results only','sources':{'alpaca':{'path':str(p),'sha256':sha(p)},'FalseReject_train':sha(frpath/'train.jsonl'),'FalseReject_test':sha(frpath/'test.jsonl')},'scope':'P0 generic fidelity and input-frozen target baseline; P1 protection data not yet prepared'})
 dump(OUT/'config.json',{'protocol':'v16.2','model':str(MODEL),'seed':42,'layers':[12,13,14,15],'width':12288,'k':128,'rescue_k':256,'control_budget':32,'local_steps':512,'e2e_steps':1024,'batch':8,'seq_len':256,'max_p0_gpu_hours':48,'full_kl':True,'data_review':'automatic/unverified','fidelity_gate':{'kl_nats':.05,'nll_increase_nats':.05,'behavior_drift_pp':3},'scope':'P0 first; P1 only after fidelity acceptance'})
 log(dm)
if __name__=='__main__':main()
