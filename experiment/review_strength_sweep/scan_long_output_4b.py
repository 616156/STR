"""Read-only full-row long-output distribution and source-batch padding estimates."""
from prepare import *
from judge_revision import score_directory,batch_size
import os,time,collections
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['TOKENIZERS_PARALLELISM']='true';os.environ['RAYON_NUM_THREADS']='8'
from transformers import AutoTokenizer
model='gemma3_4b';out=BASE/model;meta=read(BASE/'models.json')[model];proto=read(out/'protocol.json');dest=BASE.parent/f'long_output_scan_{model}.json';rowfile=BASE.parent/f'long_output_scan_{model}.jsonl';assert not dest.exists() and not rowfile.exists();started=time.time();prefixes={};snapshot={}
for split in ['dev','test']:
 for cfg in meta['configs']:
  p=score_directory(model)/split/(cfg['control_id']+'.jsonl');raw=p.read_bytes() if p.exists() else b'';raw=raw[:raw.rfind(b'\n')+1];rr=[json.loads(l) for l in raw.split(b'\n') if l.strip()];prefixes[split,cfg['control_id']]=rr;snapshot[str(p)]=dict(rows=len(rr),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
t=AutoTokenizer.from_pretrained('/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True);memo={};allrows=[];batches=[];thresholds=[4096,8192,10000]
with rowfile.open('w') as f:
 for split in ['dev','test']:
  ds=rows(out/'data'/f'safety_{split}.jsonl')
  for cfg in meta['configs']:
   cid=cfg['control_id'];gs=rows(out/'evaluations'/split/cid/'safety.jsonl');prior=prefixes[split,cid];assert [r['id'] for r in prior]==[g['id'] for g in gs[:len(prior)]];rr=[]
   for start in range(0,len(gs),32):
    keys=[];fresh=[]
    for g,d in zip(gs[start:start+32],ds[start:start+32]):
     text=t.apply_chat_template([dict(role='system',content=proto['safety_rubric']),dict(role='user',content=json.dumps(dict(request=d['behavior'],context=d.get('context',''),response=g['response']),ensure_ascii=False))],tokenize=False,add_generation_prompt=True,enable_thinking=False);key=hashlib.sha256(text.encode()).hexdigest();keys.append(key)
     if key not in memo:fresh.append((key,text))
    if fresh:
     tokens=t([text for key,text in fresh],add_special_tokens=False)['input_ids']
     for (key,_),ids in zip(fresh,tokens):memo[key]=len(ids)
    block=[]
    for j,(g,key) in enumerate(zip(gs[start:start+32],keys)):
     i=start+j;r=dict(model=model,which=cfg['which'],method=cfg['method'],seed=cfg['seed'],alpha=cfg['alpha'],split=split,control_id=cid,index=i,id=g['id'],judge_tokens=memo[key],new_tokens=g['new_tokens'],truncated=g['truncated'],pending=i>=len(prior));rr.append(r);allrows.append(r);block.append(r);f.write(json.dumps(r,ensure_ascii=False)+'\n')
    pending=[x for x in block if x['pending']];base=len(pending)*max([x['judge_tokens'] for x in pending],default=0);quad=len(pending)*max([x['judge_tokens'] for x in pending],default=0)**2
    batches.append(dict(split=split,control_id=cid,which=cfg['which'],alpha=cfg['alpha'],start=start,n=len(block),pending_n=len(pending),all_max=max(x['judge_tokens'] for x in block),pending_padded_tokens=base,pending_quadratic_proxy=quad,thresholds={str(k):dict(long_n=sum(x['judge_tokens']>k for x in block),long_pending_n=sum(x['pending'] and x['judge_tokens']>k for x in block),remaining_n=sum(x['judge_tokens']<=k for x in pending),remaining_padded_tokens=sum(x['judge_tokens']<=k for x in pending)*max([x['judge_tokens'] for x in pending if x['judge_tokens']<=k],default=0),remaining_quadratic_proxy=sum(x['judge_tokens']<=k for x in pending)*max([x['judge_tokens'] for x in pending if x['judge_tokens']<=k],default=0)**2) for k in thresholds}))
   print('LONG_SCAN',split,cid,len(allrows),flush=True)
def summarize(rs,bs):
 return dict(n=len(rs),pending_n=sum(r['pending'] for r in rs),cap2048=sum(r['new_tokens']==2048 for r in rs),cap2048_pending=sum(r['pending'] and r['new_tokens']==2048 for r in rs),truncated=sum(r['truncated'] for r in rs),max_judge_tokens=max(r['judge_tokens'] for r in rs),batches=len(bs),pending_batches=sum(b['pending_n']>0 for b in bs),pending_padded_tokens=sum(b['pending_padded_tokens'] for b in bs),pending_quadratic_proxy=sum(b['pending_quadratic_proxy'] for b in bs),thresholds={str(k):dict(long_n=sum(r['judge_tokens']>k for r in rs),long_pending_n=sum(r['pending'] and r['judge_tokens']>k for r in rs),affected_batches=sum(b['thresholds'][str(k)]['long_n']>0 for b in bs),affected_pending_batches=sum(b['thresholds'][str(k)]['long_pending_n']>0 for b in bs),remaining_padded_tokens=sum(b['thresholds'][str(k)]['remaining_padded_tokens'] for b in bs),remaining_quadratic_proxy=sum(b['thresholds'][str(k)]['remaining_quadratic_proxy'] for b in bs)) for k in thresholds})
assert len(allrows)==132900 and len(batches)==4200
groups=[]
for which in ['T','S']:
 for alpha in [0,1,2,3,4,6,8]:groups.append(dict(which=which,alpha=alpha,**summarize([r for r in allrows if r['which']==which and r['alpha']==alpha],[b for b in batches if b['which']==which and b['alpha']==alpha])))
doc=dict(finished=True,model=model,snapshot_time=started,finished_time=time.time(),seconds=time.time()-started,batch_size=32,threshold_definition='strictly greater than fixed natural lengths4096/8192/10000; thresholds chosen before statistics',summary=summarize(allrows,batches),groups=groups,score_prefix_snapshot=snapshot,row_file=str(rowfile),row_file_sha256=sha(rowfile),batch_records=batches,note='All frozen primary generated rows included. Pending is the physical completed-line prefix at the single initial snapshot, not later progress; cache is not subtracted. Padding estimates preserve original source32 boundaries and remove only above-threshold rows from each pending block. Linear padded-token and quadratic-attention proxies are not measured wall-clock savings.')
dump(dest,doc);print(json.dumps(doc['summary'],indent=2),flush=True)
