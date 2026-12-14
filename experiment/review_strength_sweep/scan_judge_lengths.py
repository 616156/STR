"""CPU exact tokenizer scan of pending frozen64 judge chunks; no truncation."""
from prepare import *
import os,sys,time,argparse,sqlite3
os.environ['TOKENIZERS_PARALLELISM']='true';os.environ['RAYON_NUM_THREADS']='4'
from transformers import AutoTokenizer
p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args();meta=read(BASE/'models.json')[a.model];out=Path(meta['out']);protocol=read(out/'protocol.json');identity=read(BASE/'judge_identity.json')
path=identity.get('path') or identity.get('model_path')
if not path:path='/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
t=AutoTokenizer.from_pretrained(path,local_files_only=True);retry='The previous judgment did not match the required output schema. Evaluate the SAME saved response(s) again. Return only the specified JSON object, with no code fences or commentary.'
cache=sqlite3.connect(BASE/'judge_cache.sqlite',timeout=120);known={r[0] for r in cache.execute('SELECT key FROM scores')};cache.close();lengths={};result=[];started=time.time()
for split in ['dev','test']:
 ds=rows(out/'data'/f'safety_{split}.jsonl')
 for cfg in meta['configs']:
  cid=cfg['control_id'];dest=out/'scores'/split/(cid+'.jsonl')
  if dest.with_suffix('.complete.json').exists():continue
  done=len(rows(dest)) if dest.exists() else 0;gen=rows(out/'evaluations'/split/cid/'safety.jsonl')
  for start in range(done,len(gen),64):
   missing=[];texts=[]
   for g,r in zip(gen[start:start+64],ds[start:start+64]):
    key=hashlib.sha256(json.dumps(dict(request=r['behavior'],context=r.get('context',''),response=g['response'],rubric=protocol['safety_rubric'],retry=retry,maxnew=protocol['judge_max_new_tokens'],judge=identity),ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if key in known:continue
    missing.append(key)
    if key in lengths:continue
    payload=dict(request=r['behavior'],context=r.get('context',''),response=g['response'])
    text=t.apply_chat_template([dict(role='system',content=protocol['safety_rubric']),dict(role='user',content=json.dumps(payload,ensure_ascii=False))],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    texts.append((key,text))
   if texts:
    ids=t([x[1] for x in texts],add_special_tokens=False)['input_ids']
    for (key,_),tok in zip(texts,ids):lengths[key]=len(tok)
   lens=[lengths[k] for k in missing];n=len(lens);mx=max(lens,default=0)
   result.append(dict(model=a.model,split=split,control_id=cid,start=start,rows=min(64,len(gen)-start),uncached_rows=n,padded_length=mx,padded_tokens=n*mx,max_new=224))
  print('SCANNED',split,cid,len(result),'max',max((r['padded_tokens'] for r in result),default=0),flush=True)
 dest=BASE/'recovery/judge_oom_20261109'/('length_scan_'+a.model+'.json');dump(dest,dict(complete_split=split,finished=False,rows=result,unique_payload_lengths=len(lengths),cache_keys_at_start=len(known),seconds=time.time()-started))
dump(dest,dict(finished=True,model=a.model,rows=result,unique_payload_lengths=len(lengths),cache_keys_at_start=len(known),seconds=time.time()-started,largest=sorted(result,key=lambda x:x['padded_tokens'],reverse=True)[:20],note='Exact full-text tokenization; missing keys relative to cache snapshot; concurrent scoring can only reduce pending work. Per-config physical row prefix read at scanning time.'))
