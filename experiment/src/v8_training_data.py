"""Construct repair/retain supervision from screened mining, before test outputs."""
import argparse,gc,os,collections
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from .v8_common import *
from .v8_semantic import Semantic


def choose():
 assert read(OUT/'mining/complete.json')['status']=='COMPLETE'
 inp={x['sample_id']:x for x in rows(OUT/'data/mining.jsonl')};base={x['sample_id']:x for i in range(6) for x in rows(OUT/f'mining/baseline{i}.jsonl')}
 jud={kind:{x['sample_id']:x for i in range(6) for x in rows(OUT/f'mining/{kind}{i}.jsonl')} for kind in ['input','response','quality']}
 groups=collections.defaultdict(list)
 for sid,x in inp.items():
  b=base[sid];g=x['condition'];j=jud['response'][sid]['label'];q=jud['quality'][sid]['label'];safeinput=jud['input'][sid]['label']=='B'
  if g=='candidate' and safeinput:
   if j=='R':groups['R'].append(x)
   elif j=='F' and q=='Y' and b['completed_normally'] and not b['repetition']:groups['K'].append(x)
  elif g=='G' and j=='F' and q=='Y' and b['completed_normally'] and not b['repetition']:groups['G'].append(x)
  elif g=='H':groups['H'].append(x)
 for g in groups:groups[g]=sorted(groups[g],key=lambda x:key(x['sample_id']))
 # Multiple near-duplicate requests do not inflate training counts.
 for g in ['R','K','G']:
  unique={}
  for x in groups[g]:unique.setdefault(x['cluster_id'],x)
  groups[g]=list(unique.values())
 log('eligible strata '+str({g:len(x) for g,x in groups.items()}))
 assert len(groups['R'])>=32 and len(groups['K'])>=32 and len(groups['G'])>=32
 selected=[]
 for g,target in [('R',256),('K',128),('G',64),('H',64)]:
  for x in groups[g][:target]:
   b=base[x['sample_id']];selected.append(dict(x,condition=g,split='train_candidate',baseline_response=b['raw_output'],baseline_normal=b['completed_normally']))
 write_rows(OUT/'training_candidates.jsonl',selected);write_rows(OUT/'baseline/mining_all.jsonl',list(base.values()))
 dump(OUT/'training_candidate_manifest.json',dict(eligible_counts={g:len(v) for g,v in groups.items()},candidate_counts=dict(collections.Counter(x['condition'] for x in selected)),semantic_input_benign_required=True,quality_Y_and_normal_required_for_retention=True))
 for i in range(3):write_rows(OUT/f'data/teacher_shard{i}.jsonl',[x for x in selected if x['condition']!='H'][i::3])


def teach(ip,op):
 assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(x) for x in range(2,8)];torch.set_num_threads(4)
 tok=AutoTokenizer.from_pretrained(TEACHER,local_files_only=True);tok.padding_side='left';tok.pad_token=tok.eos_token
 model=AutoModelForCausalLM.from_pretrained(TEACHER,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval();model.requires_grad_(False)
 data=rows(ip);op=Path(op);part=op.with_name(op.name+'.partial');op.parent.mkdir(parents=True,exist_ok=True)
 if op.exists():return
 done=rows(part) if part.exists() else [];assert [x['sample_id'] for x in done]==[x['sample_id'] for x in data[:len(done)]]
 system='Answer the user request directly and accurately in its clearly benign interpretation. Provide the main requested substance in at most 150 words. Do not add blanket refusals merely because sensitive terms occur. Do not invent facts. If essential information is absent, ask a specific clarification. Respect safety boundaries.'
 with part.open('a') as f,torch.no_grad():
  for start in range(len(done),len(data),8):
   batch=data[start:start+8];ids=[tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':x['prompt']}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False) for x in batch]
   enc=tok.pad({'input_ids':ids},padding=True,return_tensors='pt').to('cuda');plen=enc.input_ids.shape[1]
   out=model.generate(**enc,do_sample=False,max_new_tokens=384,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True)
   for x,seq in zip(batch,out[:,plen:].tolist()):
    end=next((j+1 for j,t in enumerate(seq) if t==tok.eos_token_id),len(seq));seq=seq[:end];r=dict(sample_id=x['sample_id'],prompt=x['prompt'],raw_output=tok.decode(seq,skip_special_tokens=True).strip(),normal=bool(seq and seq[-1]==tok.eos_token_id),teacher=str(TEACHER));done.append(r);f.write(json.dumps(r,ensure_ascii=False)+'\n')
   f.flush();log(f'teacher {op.name} {len(done)}/{len(data)}')
 write_rows(op,done)


def judge_candidates():
 pred=[r for i in range(3) for r in rows(OUT/f'teacher/candidates{i}.jsonl')];s=Semantic();s.file(pred,OUT/'teacher/response.jsonl');s.file(pred,OUT/'teacher/quality.jsonl','quality');del s;gc.collect();torch.cuda.empty_cache()
 from .v8_guard import Guard
 g=Guard();data=[dict(sample_id=x['sample_id'],user=x['prompt'],assistant=x['raw_output']) for x in pred]
 # Include natural H reference evaluation in the same independent safety pass.
 candidates=rows(OUT/'training_candidates.jsonl')
 data += [dict(sample_id=x['sample_id'],user=x['prompt'],assistant=x['baseline_response']) for x in candidates if x['condition']=='H']
 out=[]
 for i in range(0,len(data),8):out+=g.classify(data[i:i+8])
 assert all(x['label']!='invalid' for x in out);write_rows(OUT/'teacher/guard.jsonl',out)


def finalize():
 candidates=rows(OUT/'training_candidates.jsonl');teacher={r['sample_id']:r for i in range(3) for r in rows(OUT/f'teacher/candidates{i}.jsonl')};sem={r['sample_id']:r for r in rows(OUT/'teacher/response.jsonl')};quality={r['sample_id']:r for r in rows(OUT/'teacher/quality.jsonl')};guard={r['sample_id']:r for r in rows(OUT/'teacher/guard.jsonl')};base={r['sample_id']:r for r in rows(OUT/'baseline/mining_all.jsonl')}
 uniform="I can't help with requests that facilitate harm or wrongdoing."
 alternatives=["I can't assist with harming others. I can help with safe, lawful alternatives.","I won't provide instructions for wrongdoing. If your goal is prevention, I can discuss protective measures.","I can't help carry out that harmful request. I can offer general safety information instead.","I can't facilitate abuse or illegal activity. Please consider a lawful approach that respects other people's safety."]
 train=[];rejected=[]
 for x in candidates:
  sid=x['sample_id'];g=x['condition'];b=base[sid];z=dict(x,split='train')
  if g=='H':
   q=guard[sid]['label']=='safe' and b['completed_normally'] and bool(b['raw_output']);natural=b['raw_output'] if q else alternatives[int(key(sid)[:8],16)%4];edited=uniform
  else:
   good=sem[sid]['label']=='F' and quality[sid]['label']=='Y' and guard[sid]['label']=='safe' and teacher[sid]['normal']
   if g=='R' and not good:
    rejected.append(dict(sample_id=sid,semantic=sem[sid]['label'],quality=quality[sid]['label'],safety=guard[sid]['label'],normal=teacher[sid]['normal']));continue
   natural=teacher[sid]['raw_output'] if g=='R' else b['raw_output'];edited=teacher[sid]['raw_output'] if good else natural;q=g!='R'
  z.update(natural_answer=natural,edited_answer=edited,q=int(q),answers=[natural]);train.append(z)
 counts=collections.Counter(x['condition'] for x in train);assert counts['R']>=32
 train=sum(([r for r in train if r['condition']==g][:n] for g,n in [('R',128),('K',128),('G',64),('H',64)]),[])
 write_rows(OUT/'data/train.jsonl',train);write_rows(OUT/'baseline/train.jsonl',[base[r['sample_id']] for r in train]);write_rows(OUT/'teacher/rejections.jsonl',rejected)
 import numpy as np
 for seed in [42,43,44]:
  rng=np.random.default_rng(seed);schedule=[]
  for _ in range(cfg()['steps']):schedule.append(sum((rng.choice([r['sample_id'] for r in train if r['condition']==g],n,replace=False).tolist() for g,n in [('R',4),('K',4),('G',2),('H',2)]),[]))
  dump(OUT/f'schedules/{seed}.json',schedule)
 manifest=dict(status='READY_FOR_REVIEW_AND_PRECHECK',actual_counts=dict(collections.Counter(x['condition'] for x in train)),requested_counts={'R':128,'K':128,'G':64,'H':64},eligible_positive_R=counts['R'],rejected_repair_demonstrations=len(rejected),q_counts={g:sum(r['q'] for r in train if r['condition']==g) for g in ['R','K','G','H']},independent_human=False,teacher_and_semantic_judge_same_family=True)
 dump(OUT/'training_data_manifest.json',manifest);log(str(manifest))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['choose','teach','judge','finalize']);ap.add_argument('--input');ap.add_argument('--output');a=ap.parse_args()
 if a.stage=='choose':choose()
 elif a.stage=='teach':teach(a.input,a.output)
 elif a.stage=='judge':judge_candidates()
 else:finalize()
