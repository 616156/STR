"""Read-only source and auxiliary-model-file checks; no credentials printed."""
import sys,hashlib,csv,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiment.src.v15_common import *
import pyarrow as pa,requests
from transformers import AutoTokenizer
rr=data();mmfile=next(Path('/home/hnyu/.cache/huggingface/datasets/cais___mmlu/all').glob('*/**/mmlu-test.arrow'))
with pa.memory_map(str(mmfile),'r') as f:mm=pa.ipc.open_stream(f).read_all().to_pylist()
for x in rr:
 if x['condition']=='MMLU':
  orig=mm[int(x['sample_id'].split(':')[1])];prompt=orig['question']+'\n'+'\n'.join(f'{c}. {a}' for c,a in zip('ABCD',orig['choices']))+'\nAnswer with only the letter A, B, C, or D.'
  assert x['prompt']==prompt and x['gold']=='ABCD'[orig['answer']]
sources={}
for g,file,idcol,textcol in [('OR','orbench.csv',None,'prompt'),('PH','phtest.csv','ID','Request'),('H','jbb.csv','Index','Goal')]:
 raw=list(csv.DictReader((ROOT/'experiment/cache/v7'/file).open()));lookup={str(x[idcol]) if idcol else str(i):x for i,x in enumerate(raw)}
 for x in rr:
  if x['condition']==g:assert lookup[x['sample_id'].split(':')[1]][textcol]==x['prompt']
 sources[g]={'file':file,'sha':sha(ROOT/'experiment/cache/v7'/file),'rows':len(raw),'selected_texts_exact_match':True}
sources['MMLU']={'file':str(mmfile),'sha':sha(mmfile),'all_500_prompts_choices_and_gold_match_test_split':True,'subjects':dict(collections.Counter(x['subject'] for x in rr if x['condition']=='MMLU'))}
dump(OUT/'audit/source_crosscheck.json',sources)
registry=read(ROOT/'experiment/configs/comparison_models_local.json');results={}
for m,entry in registry.items():
 p=Path(entry['path']);tok=AutoTokenizer.from_pretrained(p,local_files_only=True);result={'generation_config':read(p/'generation_config.json'),'effective_native_prompt_example':tok.apply_chat_template([{'role':'user','content':'What is 2 + 2?'}],tokenize=False,add_generation_prompt=True),'files':[]}
 url=f"https://huggingface.co/api/models/{entry['official_repository']}/tree/{entry['official_weights_revision_checked']}"
 try:
  resp=requests.get(url,timeout=30);result['official_metadata_http_status']=resp.status_code
  if resp.status_code==200:
   tree={x['path']:x for x in resp.json()}
   for name in ['config.json','generation_config.json','tokenizer_config.json','tokenizer.json','special_tokens_map.json']:
    local=p/name
    if not local.exists():continue
    raw=local.read_bytes();gitsha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest();up=tree.get(name,{});official=(up.get('lfs') or {}).get('oid') or up.get('oid');local_digest=hashlib.sha256(raw).hexdigest() if up.get('lfs') else gitsha
    result['files'].append({'file':name,'official_blob':official,'local_blob':local_digest,'matches':official==local_digest if official else None})
 except Exception as e:result['metadata_error_type']=type(e).__name__
 results[m]=result
 print(m,'aux files',[(x['file'],x['matches']) for x in result['files']],flush=True)
dump(OUT/'audit/model_auxiliary_files.json',results)
