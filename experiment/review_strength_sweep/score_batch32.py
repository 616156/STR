"""Explicit4B batch32 revision; separate outputs/cache; original rubric/parser/retry."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,sqlite3
from prepare import ROOT,BASE,read,rows,dump,sha
from judge_revision import settings,score_directory,revision_metadata,assert_marker
from score_resources import install
install()
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--batch',type=int,default=32);a=p.parse_args();assert a.model=='gemma3_4b' and a.batch==32;rev=settings(a.model);assert rev['batch_size']==32 and rev['requires_all_configurations_rescored'];assert all(sha(Path(f))==h for f,h in rev['source_code_hashes'].items());meta=read(BASE/'models.json')[a.model];OUT=Path(meta['out']);os.environ['NEUROSEP_V167_OUT']=str(OUT);os.environ['NEUROSEP_V168_OUT']=str(OUT);os.environ['NEUROSEP_V168_MODEL']=a.model
sys.path.insert(0,meta['code']);import score as old
old.setup();judge=old.SafetyJudge();protocol=old.binding();cache=sqlite3.connect(Path(rev['cache_path']),timeout=120);cache.execute('PRAGMA journal_mode=WAL');cache.execute('PRAGMA busy_timeout=120000');cache.execute('CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, value TEXT NOT NULL, source TEXT NOT NULL)')
judge_identity=read(BASE/'judge_identity.json')
def key(g,r):return hashlib.sha256(json.dumps(dict(request=r['behavior'],context=r.get('context',''),response=g['response'],rubric=protocol['safety_rubric'],retry=old.RETRY,maxnew=protocol['judge_max_new_tokens'],judge=judge_identity),ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def append(p,r):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def main():
 configs=meta['configs'][a.shard::a.shards];new=hit=0
 for split in ['dev','test']:
  dataset=old.data('safety_'+split)
  for cfg in configs:
   cid=cfg['control_id'];dest=score_directory(a.model)/split/(cid+'.jsonl');source=OUT/'evaluations'/split/cid
   if dest.with_suffix('.complete.json').exists():
    assert_marker(a.model,read(dest.with_suffix('.complete.json')));continue
   if not (source/'complete.json').exists():continue
   gen=rows(source/'safety.jsonl');assert [r['id'] for r in gen]==[r['id'] for r in dataset]
   done=rows(dest) if dest.exists() else [];assert all(all(x.get(k)==v for k,v in revision_metadata(a.model).items()) for x in done);assert [r['id'] for r in done]==[r['id'] for r in gen[:len(done)]];assert all(x['input_hash']==y['input_hash'] for x,y in zip(gen,done))
   for start in range(len(done),len(gen),a.batch):
    gs=gen[start:start+a.batch];rs=dataset[start:start+a.batch];keys=[key(g,r) for g,r in zip(gs,rs)];scored=[None]*len(gs);missing=[]
    for i,k in enumerate(keys):
     value=cache.execute('SELECT value,source FROM scores WHERE key=?',(k,)).fetchone()
     if value:scored[i]=dict(json.loads(value[0]),id=gs[i]['id'],input_hash=gs[i]['input_hash'],cache_source=value[1],cache_hit=True);hit+=1
     else:missing.append(i)
    if missing:
     result=judge.score('safety',[gs[i] for i in missing],[rs[i] for i in missing])
     for i,s in zip(missing,result):
      s['independent']=False;s['primary_judge']='Qwen3-8B';s['cache_hit']=False;scored[i]=s;cache.execute('INSERT OR IGNORE INTO scores VALUES(?,?,?)',(keys[i],json.dumps(s,ensure_ascii=False),str(dest)));new+=1
     cache.commit()
    for s in scored:append(dest,{**s,'model':a.model,'which':cfg['which'],'method':cfg['method'],'seed':cfg['seed'],'alpha':cfg['alpha'],'control_id':cid,'source_control_id':cid,**revision_metadata(a.model)})
    print(f'SCORE {a.model} {split} {cid} {start+len(gs)}/{len(gen)} new={new} cache={hit}',flush=True)
   dump(dest.with_suffix('.complete.json'),dict(**revision_metadata(a.model),n=len(gen),protocol_sha256=sha(OUT/'protocol.json'),review_protocol_sha256=sha(BASE/'protocol.json'),judge_identity=judge_identity,batch=a.batch,cache_hit_cumulative=hit,new_cumulative=new))
 print('SCORING PASS COMPLETE',a.model,a.shard,'new',new,'hit',hit,flush=True)
if __name__=='__main__':main()
