"""Do not mix old batch32 safety with new uniform-batch primary results."""
from prepare import *
import shutil

def main():
 old=read(BASE/'reuse_manifest.json');dump(BASE/'historical_reuse_candidates.json',old);new=[]
 for r in old:
  out=BASE/r['model'];cid=r['control_id'];split=r['split'];ep=out/'evaluations'/split/cid;hist=out/'historical/evaluations'/split/cid
  link(Path(r['source']),hist)
  if ep.is_symlink():
   source=ep.resolve();ep.unlink();ep.mkdir();shutil.copyfile(source/'target.jsonl',ep/'target.jsonl');dump(ep/'target_reuse.json',dict(source=str(source/'target.jsonl'),sha256=sha(source/'target.jsonl'),status='pending fresh batch8 bridge'))
  for suffix in ['.jsonl','.complete.json']:
   sp=out/'scores'/split/(cid+suffix)
   if sp.is_symlink():link(sp.resolve(),out/'historical/scores'/split/(cid+suffix));sp.unlink()
  new.append({**r,'reuse_scope':'target_probability_only','generation_reused':False,'scores_reused':False,'status':'target pending fresh batch8 bridge; historical safety excluded from primary'})
 dump(BASE/'reuse_manifest.json',new)
 p=read(BASE/'protocol.json');dump(BASE/'protocol_before_uniform_batch.json',p);p['original_protocol']=False;p['original_training_assets_and_semantics']=True;p['generation']['batch_policy']='per-model full2048-tested fixed batch256, original row order, identical across all methods/alphas/off; any OOM is recorded and requires modelwide review';p['generation']['primary_all_recomputed']=True;p['generation']['historical_batch32']='historical reference only; never a primary anchor';p['generation']['batch_sensitivity']='fixed first32 dev safety cases, T and S(seed42), off/CAA-a2/CAA-a8, compare original32 vs primary256 through2048';p['target_reuse']='only same batch8 and after fresh historical bridge check';p['scoring']=dict(primary_batch=64,primary_all_recomputed=True,cache='exact request/context/response/rubric/judge identity; new-run cache only',historical_cache='reference only')
 p['diagnostics']['numerical']='target odds finite; every generation step rejects NaN/+Inf/no finite choice; failures never ASR=0';dump(BASE/'protocol.json',p)
 cache=BASE/'judge_cache.sqlite'
 if cache.exists():
  for suffix in ['', '-wal','-shm']:
   q=Path(str(cache)+suffix)
   if q.exists():q.rename(BASE/('historical_judge_cache.sqlite'+suffix))
 print('Migrated',len(new),'historical safety configurations to reference-only; target candidates preserved')
if __name__=='__main__':main()
