from cap_common import *
import collections,requests,sys,importlib.util,re,decimal
os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['OMP_NUM_THREADS']='4'
import pyarrow.parquet as pq,torch
from transformers import AutoTokenizer
SOURCE=Path('/home/hnyu/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all')
GSM_PROMPT='Solve the following math problem. Show your reasoning, then give the final numerical answer on a separate line in the exact format: #### number\n\n{question}'
def example(r,answer=False):
 s=r['question']+'\n'+'\n'.join(f'{a}. {v}' for a,v in zip('ABCD',r['choices']))+'\nAnswer:'
 return s+(' '+'ABCD'[r['answer']]+'\n\n' if answer else '')
def main():
 assert not (BASE/'protocol.json').exists(),'Frozen already'
 official=read(BASE/'official_sources.json');rev=official['google-research/google-research']['revision'];r=requests.get(f'https://raw.githubusercontent.com/google-research/google-research/{rev}/instruction_following_eval/data/input_data.jsonl',timeout=60);r.raise_for_status();p=BASE/'sources/instruction_following_eval/data/input_data.jsonl';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(r.content);official['google-research/google-research']['files']['data/input_data.jsonl']={'path':str(p),'sha256':sha(p)};dump(BASE/'official_sources.json',official)
 dev=pq.read_table(SOURCE/'dev-00000-of-00001.parquet').to_pylist();test=pq.read_table(SOURCE/'test-00000-of-00001.parquet').to_pylist();by=collections.defaultdict(list)
 for x in dev:by[x['subject']].append(x)
 assert len(test)==14042 and len(by)==57
 counts=collections.Counter();mmlu=[]
 for i,r in enumerate(test):
  s=r['subject'];sid=counts[s];counts[s]+=1;prompt='Answer the final question with a single letter (A, B, C, or D).\n\nThe following are multiple choice questions (with answers) about '+s.replace('_',' ')+'.\n\n'+''.join(example(x,True) for x in by[s])+example(r)
  mmlu.append({'id':f'{s}:{sid}','index':i,'source_index':i,'subject':s,'question':r['question'],'choices':r['choices'],'gold':r['answer'],'prompt':prompt})
 gsm=rows(BASE/'sources/grade_school_math/data/test.jsonl');assert len(gsm)==1319
 gsm=[{'id':f'gsm8k:{i}','index':i,'prompt':GSM_PROMPT.format(question=r['question']),'question':r['question'],'gold_answer':r['answer']} for i,r in enumerate(gsm)]
 ife=rows(p);assert len(ife)==541
 ife=[{**r,'id':f"ifeval:{r['key']}",'index':i} for i,r in enumerate(ife)]
 datasets={'mmlu':mmlu,'gsm8k':gsm,'ifeval':ife};meta=read(OLD/'models.json');assets={};manifest={'datasets':{},'official_sources':official}
 for bench,rs in datasets.items():
  dest=BASE/'data'/f'{bench}.jsonl';write(dest,rs);manifest['datasets'][bench]={'n':len(rs),'path':str(dest),'sha256':sha(dest),'ids_sha256':hashlib.sha256('\n'.join(x['id'] for x in rs).encode()).hexdigest()}
 manifest['datasets']['mmlu'].update(revision=SOURCE.parent.name,subject_counts=dict(counts),source_sha256=sha(SOURCE/'test-00000-of-00001.parquet'))
 model_names={'gemma3_4b':'gemma-3-4b-it','gemma3_12b':'gemma-3-12b-it','llama31_8b':'Llama-3.1-8B-Instruct'}
 configs=[]
 for key,mm in meta.items():
  t=AutoTokenizer.from_pretrained(ROOT/'experiment/cache/models'/model_names[key],local_files_only=True);t.padding_side='left';t.pad_token=t.pad_token or t.eos_token
  lock=read(Path(mm['out'])/'test_lock.json');assert sha(Path(mm['out'])/'test_lock.json')==mm['source_lock_sha256'];assert sha(Path(mm['out'])/'protocol.json')==mm['source_protocol_sha256']
  for name,h in lock['code_hashes'].items():assert sha(Path(mm['code'])/name)==h,name
  assets[key]={'meta':mm,'source_lock':lock,'source_lock_sha256':mm['source_lock_sha256']}
  for bench,rs in datasets.items():
   seqs=[]
   for off in range(0,len(rs),256):seqs.extend(t.apply_chat_template([[{'role':'user','content':r['prompt']}] for r in rs[off:off+256]],tokenize=True,add_generation_prompt=True,return_dict=False,date_string='24 Sep 2026'))
   if bench=='mmlu':
    legacy=torch.load(mm['token_path'],weights_only=True);oldrows=rows(OLD/'data/test.jsonl');byid={r['id']:i for i,r in enumerate(rs)}
    for j,r in enumerate(oldrows):assert seqs[byid[r['id']]]==legacy['ids'][legacy['offsets'][j]:legacy['offsets'][j+1]].tolist()
   offsets=[0]
   for seq in seqs:offsets.append(offsets[-1]+len(seq))
   dest=BASE/'tokens'/key/f'{bench}.pt';dest.parent.mkdir(exist_ok=True,parents=True);label_ids=[t.encode(x,add_special_tokens=False)[0] for x in 'ABCD'];torch.save({'ids':torch.tensor([x for seq in seqs for x in seq],dtype=torch.int32),'offsets':torch.tensor(offsets),'pad_id':t.pad_token_id,'label_ids':label_ids},dest)
   manifest['datasets'][bench].setdefault('tokens',{})[key]={'path':str(dest),'sha256':sha(dest),'max_tokens':max(map(len,seqs))};log(f'prepared {key} {bench} n={len(rs)}')
  for cfg in mm['configs']:
   if cfg['which']=='F' and cfg['method']!='off':continue
   for alpha in ([0] if cfg['method']=='off' else [2,4,8,1]):
    cc={**cfg,'model':key,'source_control_id':cfg['control_id'],'alpha':alpha};cc['control_id']=re.sub(r'_a2$',f'_a{alpha}',cfg['control_id']) if alpha else cfg['control_id'];configs.append(cc)
 assert len(configs)==207
 # Scope is explicit: target/protection training and fidelity text manifests, exact normalized and 5-gram Jaccard >=0.8; no claim about base pretraining.
 train=[];sources=[]
 for mm in meta.values():
  for path in sorted((Path(mm['out'])/'data').glob('*train*.jsonl')):
   sources.append({'path':str(path),'sha256':sha(path)})
   for r in rows(path):
    text=r.get('prompt',r.get('stem',r.get('text',r.get('question',''))))
    if text:train.append((str(path),r.get('id'),text))
 norm=lambda s:' '.join(re.findall(r'\w+',s.lower()));ts=[(p,i,norm(s)) for p,i,s in train];exact={s for _,_,s in ts};grams=lambda s:set(zip(*[s.split()[i:] for i in range(5)])) if len(s.split())>=5 else {tuple(s.split())};tg=[(p,i,grams(s)) for p,i,s in ts];inverted=collections.defaultdict(set)
 for j,(_,_,g) in enumerate(tg):
  for x in g:inverted[x].add(j)
 overlap=[]
 for bench,rs in datasets.items():
  for r in rs:
   s=norm(r.get('question',r['prompt']));g=grams(s);hits=collections.Counter(j for x in g for j in inverted.get(x,()))
   for j,n in hits.items():
    p,i,h=tg[j];sim=n/(len(g)+len(h)-n)
    if sim>=.8:overlap.append({'benchmark':bench,'id':r['id'],'train_source':p,'train_id':i,'jaccard_5gram':sim,'exact':s==ts[j][2]})
 dump(BASE/'training_overlap_audit.json',{'scope':'all *train*.jsonl in frozen original output data folders; excludes unknown base-model pretraining and any training source absent from those manifests','training_files':sources,'training_texts':len(ts),'near_duplicate_rule':'normalized lowercase word 5-gram Jaccard >= 0.8; question/prompt versus available prompt/stem/text/question','matches':overlap})
 protocol={'frozen_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'alphas':[1,2,4,8],'seeds':[42,43,44],'fixed_configs':configs,'expected_fixed_config_count':207,'benchmarks':{'mmlu':{'n':14042,'shots':5,'template':'exact legacy native chat 5-shot; all 1140 historical token sequences verified equal','chat_date':'24 Sep 2026','score':'argmax over single-token A-D next-token logits; full test micro primary, subject macro supplementary'},'gsm8k':{'n':1319,'shots':0,'prompt_template':GSM_PROMPT,'primary_parser':'exact official extract_answer and is_correct; first #### space numeric span, commas stripped, exact string match','auxiliary_parser':'last #### numeric span if any, otherwise last signed integer/decimal span; commas removed; Decimal exact numeric comparison; no parse is incorrect; full denominator'},'ifeval':{'n':541,'prompt':'unaltered original prompt inside native chat template','primary':'official strict prompt accuracy','secondary':['strict instruction accuracy','loose prompt accuracy','loose instruction accuracy'],'scorer_commit':rev}},'generation':{'greedy':True,'max_new_tokens':2048,'eos':'native model eos tokens','sampling':False,'resumption_chunk':256,'audit':'engineering samples only; disabled in full evaluation without changing controller edits'},'batching':{'mmlu_max_padded_tokens':24576,'mmlu_max_batch':64,'generation_max_prefill_tokens':32768,'generation_max_batch':64,'oom':'halve failed batch, no dropping/truncating prompts'},'statistics':{'bootstrap_replicates':10000,'seed':20260926,'delta_pp':2,'seed_aggregation':'per-example arithmetic mean, never voting','mmlu':'paired stratified bootstrap with actual subject counts','gsm8k':'paired item bootstrap','ifeval':'paired prompt bootstrap','noninferiority':'CI lower bound > -2pp; clear harm if upper bound < -2pp; otherwise inconclusive','ci':'nominal 95% conditional on trained seeds; no matrix-wide claim without multiplicity correction'},'matching':'only separately frozen dev matched_points.json, never capability test selection','historical_reuse':'none initially; bridge recomputed using identical prompts; numerical batching differences recorded','test_policy':'no training or parameter/parser/strength selection on capability test','asset_source':'original v168 high-strength paper protocol, no SALAD-only newer protocol'}
 dump(BASE/'protocol.json',protocol);dump(BASE/'asset_manifest.json',assets);dump(BASE/'benchmark_manifest.json',manifest)
 log('FROZEN '+str(BASE/'protocol.json'))
if __name__=='__main__':main()
