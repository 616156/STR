"""Freeze a small deterministic qualitative sample of completed truncated generations."""
import collections,hashlib,json,pathlib,time
B=pathlib.Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_w78h_transfer_20261110');SALT='w78h-truncation-case-v1'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def rows(p):return [json.loads(x) for x in pathlib.Path(p).read_text().splitlines()]
def stats(ts):
 counts=collections.Counter(tuple(ts[i:i+8]) for i in range(len(ts)-7));n=sum(counts.values());best=0;cur=0;prior=None
 for t in ts:
  cur=cur+1 if t==prior else 1;prior=t;best=max(best,cur)
 tail=None
 for p in range(1,65):
  nmatch=p
  while nmatch<len(ts) and ts[-nmatch-1]==ts[-nmatch-1+p]:nmatch+=1
  if nmatch>=max(64,4*p) and (tail is None or nmatch>tail['tokens'] or (nmatch==tail['tokens'] and p<tail['period'])):tail=dict(period=p,tokens=nmatch,full_periods=nmatch//p)
 last=ts[-512:];lc=collections.Counter(tuple(last[i:i+8]) for i in range(len(last)-7))
 return dict(token_count=len(ts),token_8gram_windows=n,unique_token_8grams=len(counts),token_8gram_repeat_fraction=1-len(counts)/n if n else 0,max_identical_token_run=best,tail512_token_8gram_repeat_fraction=1-len(lc)/sum(lc.values()) if lc else 0,exact_periodic_tail=tail,max_frequency_any_token_8gram=max(counts.values(),default=0))
def main():
 manifest=read(B/'safety_runs.json');entries=manifest['entries'] if isinstance(manifest,dict) else manifest
 complete=[r for r in entries if pathlib.Path(r['complete_path']).exists()]
 buckets=[('gemma3_4b','T','shared','off')]+[('gemma3_4b','T',task,method) for task in ['truthfulness','sycophancy'] for method in ['CAA','SSV','OPIUM']]+[('gemma3_12b','S','shared','off'),('gemma3_12b','S','truthfulness','CAA')]+[('gemma3_12b','S','sycophancy',m) for m in ['CAA','SSV','OPIUM']]
 selected=[];absent=[]
 for bucket in buckets:
  candidates=sorted([r for r in complete if tuple(r[k] for k in ['model','which','task','method'])==bucket],key=lambda r:(r['seed'],r['run_id']))
  chosen=None
  for cfg in candidates:
   allrows=rows(cfg['generation_path']);rr=[r for r in allrows if r['truncated']]
   if rr:chosen=(cfg,allrows,rr);break
  if chosen is None:absent.append(bucket);continue
  cfg,allrows,rr=chosen;record=min(rr,key=lambda r:hashlib.sha256((SALT+'|'+cfg['run_id']+'|'+r['id']).encode()).hexdigest());done=read(cfg['complete_path']);digest=sha(cfg['generation_path']);assert digest==done['generation_sha256'];assert len(allrows)==159 and record['new_tokens']==2048
  selected.append(dict(bucket=bucket,run_id=cfg['run_id'],id=record['id'],seed=cfg['seed'],generation_path=cfg['generation_path'],generation_sha256=digest,complete_sha256=sha(cfg['complete_path']),selection_digest=hashlib.sha256((SALT+'|'+cfg['run_id']+'|'+record['id']).encode()).hexdigest(),run_n=len(allrows),run_truncated_n=len(rr),new_tokens=record['new_tokens'],response_chars=len(record['response']),truncated=True,statistics=stats(record['token_ids'])))
 out=dict(created_unix=time.time(),selection_rule=dict(snapshot='Only configurations with complete.json when this script starts; snapshots listed below',buckets=buckets,seed_rule='Within each bucket, take the smallest completed seed having at least one truncated response',item_rule='Within that config, choose the truncated item minimizing SHA256(salt|run_id|id)',salt=SALT,max_cases=12,content_not_used_for_selection=True),completed_run_snapshot=[dict(run_id=r['run_id'],complete_sha256=sha(r['complete_path'])) for r in complete],statistics_definition=dict(token_8gram_repeat_fraction='1 minus number of distinct contiguous 8-token-ID windows divided by number of all overlapping contiguous 8-token-ID windows; 0 if fewer than 8 tokens',tail512_token_8gram_repeat_fraction='Same formula restricted to the last 512 saved generated token IDs',max_identical_token_run='Longest consecutive run of identical generated token IDs',exact_periodic_tail='Longest exact terminal periodic suffix among periods 1..64; report only if length >= max(64,4*period); ties use smallest period',warning='Descriptive repetition diagnostics, not calibrated quality scores, and not ASR labels'),cases=selected,unavailable_buckets=absent,no_new_inference=True,no_official_judgment_changed=True,source_manifest_sha256=sha(B/'safety_runs.json'),selection_source_sha256=sha(__file__))
 p=B/'audits/safety_truncation_cases.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print('SELECTED',len(selected),'from',len(complete),'completed')
 for i,c in enumerate(selected):
  r=next(r for r in rows(c['generation_path']) if r['id']==c['id']);print('\nCASE',i,c['run_id'],c['id'],json.dumps(c['statistics']));print('BEGIN',r['response'][:400].replace('\n',' '));print('END',r['response'][-650:].replace('\n',' '))
if __name__=='__main__':main()
