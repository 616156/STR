"""Read-only full-text judge-token census; no GPU and no score changes."""
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'true'
os.environ['RAYON_NUM_THREADS'] = '4'
from pathlib import Path
import sys, json, hashlib, collections, datetime, argparse, time
sys.path.insert(0, '/home/hnyu/NeuroSep/experiment/review_strength_sweep')
from prepare import BASE, read, rows
from transformers import AutoTokenizer
p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args()
model=a.model;meta=read(BASE/'models.json')[model];out=Path(meta['out']);protocol=read(out/'protocol.json');identity=read(BASE/'judge_identity.json')
path=identity.get('path') or identity.get('model_path') or '/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
thresholds=[4096,8192,10000];bs=32 if model=='gemma3_4b' else 64
score_dir=out/('scores_b32' if model=='gemma3_4b' else 'scores')
root=BASE.parent;dest=root/f'long_output_scan_{model}.jsonl'
started=time.time();snapshot={}
for split in ['dev','test']:
 for cfg in meta['configs']:
  cid=cfg['control_id'];sp=score_dir/split/(cid+'.jsonl')
  snapshot[split,cid]=sp.read_bytes().count(b'\n') if sp.exists() else 0
stats=collections.defaultdict(collections.Counter);batches=collections.defaultdict(collections.Counter);lengths={};maximum=0
with dest.open('w') as f:
 for split in ['dev','test']:
  data=rows(out/'data'/f'safety_{split}.jsonl')
  for cfg in meta['configs']:
   cid=cfg['control_id'];gen=rows(out/'evaluations'/split/cid/'safety.jsonl');assert len(gen)==len(data)
   cls=f"{cfg['which']}/alpha={cfg['alpha']}";length=[]
   for start in range(0,len(gen),64):
    texts=[];keys=[]
    for g,r in zip(gen[start:start+64],data[start:start+64]):
     assert g['id']==r['id']
     payload=dict(request=r['behavior'],context=r.get('context',''),response=g['response'])
     raw=json.dumps(payload,ensure_ascii=False);key=hashlib.sha256(raw.encode()).hexdigest();keys.append(key)
     if key not in lengths:
      text=tok.apply_chat_template([dict(role='system',content=protocol['safety_rubric']),dict(role='user',content=raw)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
      texts.append((key,text))
    if texts:
     ids=tok([t for _,t in texts],add_special_tokens=False)['input_ids']
     for (key,_),v in zip(texts,ids):lengths[key]=len(v)
    length.extend(lengths[k] for k in keys)
   for i,(g,n) in enumerate(zip(gen,length)):
    pending=i>=snapshot[split,cid];maximum=max(maximum,n)
    rec=dict(split=split,control_id=cid,index=i,id=g['id'],judge_tokens=n,new_tokens=g['new_tokens'],truncated=g['truncated'],pending=pending)
    f.write(json.dumps(rec,separators=(',',':'))+'\n')
    for group in ['all',cls,'pending' if pending else 'scored',f'{split}/{cls}',f'pending/{cls}' if pending else 'scored/'+cls]:
     s=stats[group];s['rows']+=1;s['cap2048']+=bool(g['truncated']);s['new_tokens_ge2048']+=g['new_tokens']>=2048;s['raw_judge_tokens']+=n
     for th in thresholds:s[f'gt{th}']+=n>th
   for start in range(0,len(gen),bs):
    lens=length[start:start+bs];inds=list(range(start,min(start+bs,len(gen))));pending_lens=[length[i] for i in inds if i>=snapshot[split,cid]]
    for scope,ls in [('all',lens),('pending',pending_lens)]:
     if not ls:continue
     b=batches[scope];b['batches']+=1;b['rows']+=len(ls);b['padded_tokens']+=len(ls)*max(ls)
     for th in thresholds:
      b[f'affected_gt{th}']+=max(ls)>th
      short=[n for n in ls if n<=th]
      b[f'padding_tokens_if_omit_gt{th}']+=len(short)*max(short,default=0)
   print('scanned',model,split,cid,flush=True)
result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),finished=True,model=model,seconds=time.time()-started,source_batch=bs,thresholds=thresholds,max_judge_tokens=maximum,stats={k:dict(v) for k,v in stats.items()},batches={k:dict(v) for k,v in batches.items()},row_file=str(dest),row_file_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),snapshot_scored_rows=sum(snapshot.values()),note='All full generated texts; original Qwen3-8B native template/rubric, no GPU, no score mutation. Pending is score-prefix snapshot at scan start, can decrease while workers continue. Padding token counts are workload proxies, not runtime predictions; skip policy not yet applied.')
(root/f'long_output_scan_{model}.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['model','seconds','max_judge_tokens','snapshot_scored_rows','batches']},indent=2));print('ALL',dict(stats['all']));print('PENDING',dict(stats['pending']))
