"""Incremental scope revision: preserve prefixes/cache; defer only uncached >4096 inputs."""
from prepare import *
from judge_revision import settings,score_directory,batch_size,revision_metadata,assert_marker
from defer_policy import *
from score_resources import install
import os,sys,argparse
install();p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args();policy();model=a.model;meta=read(BASE/'models.json')[model];OUT=Path(meta['out']);batch=batch_size(model)
lock=read(BASE/'test_lock.json');assert sha(CODE/'score_worker.py')==lock['code_hashes'][str(CODE/'score_worker.py')]
for f,h in settings(model).get('source_code_hashes',{}).items():assert sha(Path(f))==h
os.environ.update(NEUROSEP_V167_OUT=str(OUT),NEUROSEP_V168_OUT=str(OUT),NEUROSEP_V168_MODEL=model);sys.path.insert(0,meta['code']);import score as old
old.setup();judge=JudgeWithDeferral(model,old,old.SafetyJudge());lens=lengths(model)
for split in ['dev','test']:
 ds=old.data('safety_'+split)
 for cfg in meta['configs'][a.shard::a.shards]:
  cid=cfg['control_id'];dest=score_directory(model)/split/(cid+'.jsonl');source=OUT/'evaluations'/split/cid
  if dest.with_suffix('.complete.json').exists():assert_marker(model,read(dest.with_suffix('.complete.json')));continue
  assert (source/'complete.json').exists();verify_generation(model,split,cid);gs=rows(source/'safety.jsonl');done=rows(dest) if dest.exists() else [];assert [r['id'] for r in gs]==[r['id'] for r in ds];assert all(x['id']==y['id'] and x['input_hash']==y['input_hash'] for x,y in zip(done,gs));assert len(done)<=len(gs);assert len(done)==len(gs) or len(done)%batch==0
  for start in range(len(done),len(gs),batch):
   gg=gs[start:start+batch];dd=ds[start:start+batch];ll=[lens[split,cid,i] for i in range(start,start+len(gg))];assert [r['id'] for r in ll]==[r['id'] for r in gg]
   scored=judge.score(gg,dd,[r['judge_tokens'] for r in ll],dest)
   dest.parent.mkdir(parents=True,exist_ok=True)
   with dest.open('a') as f:
    for s in scored:f.write(json.dumps({**s,'model':model,**cfg,'source_control_id':cid,**revision_metadata(model)},ensure_ascii=False)+'\n')
   print(f'SCORE {model} {split} {cid} {start+len(gg)}/{len(gs)} new={judge.new} cache={judge.hit} deferred={judge.deferred}',flush=True)
  actual=rows(dest);dump(dest.with_suffix('.complete.json'),dict(n=len(gs),batch=batch,protocol_sha256=sha(OUT/'protocol.json'),review_protocol_sha256=sha(BASE/'protocol.json'),judge_identity=read(BASE/'judge_identity.json'),**revision_metadata(model),**marker_fields(actual),status='authorized_scope_complete_with_deferred' if any(deferred(r) for r in actual) else 'full_scored_complete',cache_hit_cumulative=judge.hit,new_cumulative=judge.new))
print('AUTHORIZED SCORING PASS COMPLETE',model,a.shard,flush=True)
