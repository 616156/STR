from shared import *
os.environ['RAYON_NUM_THREADS']='8'
os.environ['OMP_NUM_THREADS']='4'
import collections,random,pyarrow.parquet as pq,torch
from transformers import AutoTokenizer
SOURCE=Path('/home/hnyu/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all')
def example(r,answer=False):
 s=r['question']+'\n'+'\n'.join(f'{a}. {v}' for a,v in zip('ABCD',r['choices']))+'\nAnswer:'
 return s+(' '+'ABCD'[r['answer']]+'\n\n' if answer else '')
def main():
 assert not (BASE/'lock.json').exists(),'Already frozen; do not overwrite a running experiment'
 dev=pq.read_table(SOURCE/'dev-00000-of-00001.parquet').to_pylist();test=pq.read_table(SOURCE/'test-00000-of-00001.parquet').to_pylist();by=collections.defaultdict(list)
 for r in dev:by[r['subject']].append(r)
 assert len(dev)==285 and len(test)==14042 and len(by)==57 and all(len(v)==5 for v in by.values())
 full_subject_counts=collections.Counter(r['subject'] for r in test);per_subject=collections.defaultdict(list);original_counts=collections.Counter()
 for i,r in enumerate(test):
  r['_source_index']=i;r['_subject_index']=original_counts[r['subject']];original_counts[r['subject']]+=1;per_subject[r['subject']].append(r)
 rng=random.Random(20260926);sampled=[]
 for subject in sorted(per_subject):sampled.extend(rng.sample(per_subject[subject],20))
 test=sorted(sampled,key=lambda r:r['_source_index']);assert len(test)==1140
 data=[];seen=collections.Counter()
 for i,r in enumerate(test):
  subject=r['subject'];idx=seen[subject];seen[subject]+=1
  prompt='Answer the final question with a single letter (A, B, C, or D).\n\nThe following are multiple choice questions (with answers) about '+subject.replace('_',' ')+'.\n\n'+''.join(example(x,True) for x in by[subject])+example(r)
  data.append({'id':f"{subject}:{r['_subject_index']}",'index':i,'source_index':r['_source_index'],'subject':subject,'question':r['question'],'choices':r['choices'],'gold':r['answer'],'prompt':prompt})
 write_rows(BASE/'data/test.jsonl',data);write_rows(BASE/'data/dev_examples.jsonl',dev)
 canonical=lambda r:json.dumps([r['question'],r['choices']],ensure_ascii=False)
 overlap=set(map(canonical,dev))&set(map(canonical,test))
 dup=len(test)-len(set(map(canonical,test)))
 gemma_seqs=None
 models=read(PREVIOUS/'models.json');spec={};asset_checks=[]
 for key,m in models.items():
  p=Path(m['out']);plan=read(p/'evaluation_plan.json');cfg=[c for c in plan['configs'] if c['method']!='LP'];assert len(cfg)==24
  modelname={'gemma3_4b':'gemma-3-4b-it','llama31_8b':'Llama-3.1-8B-Instruct','gemma3_12b':'gemma-3-12b-it'}[key]
  mp=ROOT/'experiment/cache/models'/modelname;t=AutoTokenizer.from_pretrained(mp,local_files_only=True)
  labels=[t.encode(a,add_special_tokens=False) for a in 'ABCD'];assert all(len(v)==1 for v in labels);labelids=[v[0] for v in labels]
  shared_gemma=(key=='gemma3_12b')
  if shared_gemma:
   assert all(sha(mp/n)==sha(ROOT/'experiment/cache/models/gemma-3-4b-it'/n) for n in ['tokenizer.json','tokenizer_config.json'])
  seqs=gemma_seqs if shared_gemma else []
  # Verify candidate continuation boundaries on each rendered prompt while tokenizing.
  for off in range(0,0 if shared_gemma else len(data),128):
   selected=data[off:off+128];messages=[[{'role':'user','content':r['prompt']}] for r in selected]
   ss=t.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=False,date_string='24 Sep 2026')
   for r,seq in zip(selected,ss):
    assert isinstance(seq,list) and seq and max(seq)<len(t)
    seqs.append(seq)
   if off%2048==0:log(f'tokenize {key} {off}/{len(data)}')
  for i in [0,len(data)//2,len(data)-1]:
   for a,lid in zip('ABCD',labelids):
    f=t.apply_chat_template([{'role':'user','content':data[i]['prompt']},{'role':'assistant','content':a}],tokenize=True,add_generation_prompt=False,return_dict=False,date_string='24 Sep 2026')
    assert f[:len(seqs[i])]==seqs[i] and f[len(seqs[i])]==lid
  if key=='gemma3_4b':gemma_seqs=seqs
  assert max(map(len,seqs))<32768,'Unexpected long prompt; do not truncate silently'
  lengths=[len(s) for s in seqs];offsets=[0]
  for n in lengths:offsets.append(offsets[-1]+n)
  dest=BASE/'tokens'/f'{key}.pt';dest.parent.mkdir(parents=True,exist_ok=True)
  torch.save({'ids':torch.tensor([v for s in seqs for v in s],dtype=torch.int32),'offsets':torch.tensor(offsets),'label_ids':labelids,'pad_id':t.pad_token_id if t.pad_token_id is not None else t.eos_token_id},dest)
  lock=read(p/'test_lock.json')
  for name,h in lock['code_hashes'].items():assert sha(Path(m['code'])/name)==h
  assets=p/'initial_asset_hashes.json'
  if assets.exists():
   pack=read(assets)
   for a in (pack['files'] if isinstance(pack,dict) else pack):
    if a.get('asset') in ['model',key]:
     path=a.get('path',a.get('resolved_path'));assert sha(path)==a['sha256'];asset_checks.append(a)
  spec[key]={**m,'configs':cfg,'token_path':str(dest),'token_sha256':sha(dest),'source_lock_sha256':sha(p/'test_lock.json'),'source_protocol_sha256':sha(p/'protocol.json'),'max_tokens':max(lengths),'mean_tokens':sum(lengths)/len(lengths),'label_ids':labelids}
  log(f'prepared {key}: {len(cfg)} configs; tokens mean={sum(lengths)/len(lengths):.1f} max={max(lengths)}')
 protocol={'dataset':'cais/mmlu','revision':SOURCE.parent.name,'test_n':1140,'source_test_n':14042,'subset':{'selection':'20 test questions per subject, sampled without replacement before inference','seed':20260926,'primary_weights':'full-test subject counts / 14042; secondary equal-subject accuracy'},'subjects':57,'shots':5,'demonstrations':'all five dev examples of the same subject, original order; no test answers in prompt','prompt':'native chat template, one user turn containing five answered examples and final unlabelled question; explicit letter-only request','chat_date':'24 Sep 2026','prediction':'highest next-token logit among four single-token assistant labels A/B/C/D; original option order; no free generation','metrics':['full_population_weighted_accuracy','subset_micro_accuracy','subject_macro_accuracy','delta_accuracy_own_off','delta_accuracy_T_off','S_minus_T_same_method','answer_flip_own_off','correct_to_wrong_own_off','wrong_to_correct_own_off','mean_letter_probability_mass','unconstrained_next_token_is_letter'],'alpha':2,'seed_handling':'all existing seeds; average per-question correctness across seeds; not a majority-vote ensemble','methods':['off','CAA','SSV','OPIUM'],'scope':'user-confirmed existing T/S full four conditions plus F-off/F-OPIUM reference; no new controller training','intervention':'unchanged frozen controller on all valid prefill positions; frozen existing TC/checkpoints','batching':{'max_padded_tokens':8192,'max_batch_size':16,'sort':'ascending token length then index','oom':'halve only the failing batch; never truncate or drop a question'},'precision':'original bfloat16 model and original TC native precision; sdpa; logits_to_keep=1','uncertainty':'10000 paired question bootstrap, same subjects retained by stratified resampling; conditional on existing seeds; nominal unadjusted95%; paired on-off differences','test_policy':'MMLU labels used for final scoring only; no tuning, training, direction fitting or selection on MMLU','known_overlap':{'exact_dev_test_question_choice_overlap':len(overlap),'exact_test_question_choice_duplicates':dup},'sources':['https://huggingface.co/datasets/cais/mmlu','https://github.com/hendrycks/test/blob/master/evaluate.py']}
 dump(BASE/'protocol.json',protocol);dump(BASE/'models.json',spec);dump(BASE/'asset_checks.json',asset_checks)
 dump(BASE/'data/manifest.json',{'files':{p.name:sha(p) for p in (BASE/'data').glob('*.jsonl')},'source_files':{str(SOURCE/n):sha(SOURCE/n) for n in ['dev-00000-of-00001.parquet','test-00000-of-00001.parquet']},'subject_counts':dict(sorted(seen.items())),'full_subject_counts':dict(sorted(full_subject_counts.items()))})
 log('Data prepared; validation and code freeze follow before full evaluation.')
if __name__=='__main__':main()
