"""One-off user-authorized batch-boundary scope transition, separate from failures."""
from prepare import *
import os,sys,signal,time,subprocess
import run_recovery as rr,recovery_integrity
from judge_revision import score_directory,batch_size
from defer_policy import POLICY,policy
EVID=BASE/'recovery/judge_oom_20261109';ARC=EVID/'length_scope_transition';ARC.mkdir(exist_ok=True)
def proc_state(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[0]
 except FileNotFoundError:return None
def log_tail(rec):
 p=BASE/'logs'/(rec['id']+'.log')
 with p.open('rb') as f:f.seek(max(0,p.stat().st_size-32768));return f.read().decode('utf-8',errors='replace').split('\n')
def validate_boundaries(rec):
 cs=read(BASE/'models.json')[rec['model']]['configs'];a=rec['argv'];sh=int(a[a.index('--shard')+1]);ns=int(a[a.index('--shards')+1]);out=[]
 for c in cs[sh::ns]:
  for split in ['dev','test']:
   p=score_directory(rec['model'])/split/(c['control_id']+'.jsonl')
   if not p.exists():continue
   raw=p.read_bytes();assert not raw or raw.endswith(b'\n');rs=[json.loads(x) for x in raw.split(b'\n') if x.strip()];gs=rows(BASE/rec['model']/'evaluations'/split/c['control_id']/'safety.jsonl')
   assert len(rs)<=len(gs) and (len(rs)==len(gs) or len(rs)%batch_size(rec['model'])==0)
   assert all((x['id'],x['input_hash'])==(y['id'],y['input_hash']) for x,y in zip(rs,gs))
   out.append(dict(path=str(p),n=len(rs),full_n=len(gs),sha256=sha(p)))
 return out
def main():
 policy();current=read(BASE/'CURRENT_RUN.json');assert rr.process_matches(current['pid'],current['argv'],current['start_ticks'])
 dump(ARC/'coordinator_before.json',current);dump(ARC/'queue_before.json',read(BASE/'queue_status.json'))
 os.kill(current['pid'],signal.SIGTERM)
 for _ in range(200):
  if not rr.process_matches(current['pid'],current['argv'],current['start_ticks']):break
  time.sleep(.05)
 assert not rr.process_matches(current['pid'],current['argv'],current['start_ticks'])
 q=read(BASE/'queue_status.json');active=list(q['active'].values());assert len(active)==8
 dump(ARC/'workers_before.json',active);left={r['id']:r for r in active};ledger=[];started=time.time()
 while left:
  for jid,rec in list(left.items()):
   if not rr.process_matches(rec['pid'],rec['argv'],rec['start_ticks']):
    import tail_tasks
    assert tail_tasks.strict_complete(rec),'Worker disappeared with incomplete artifacts'
    rec.update(status='complete',returncode=0,seconds=time.time()-rec['started']);dump(BASE/'jobs'/(jid+'.json'),rec);ledger.append(dict(id=jid,natural_completion=True,time=time.time()));del left[jid];continue
   lines=[x for x in log_tail(rec) if x.strip()]
   if not lines or not lines[-1].startswith('SCORE '):continue
   os.kill(rec['pid'],signal.SIGSTOP)
   for _ in range(100):
    if proc_state(rec['pid']) in ['T','t']:break
    time.sleep(.001)
   assert proc_state(rec['pid']) in ['T','t']
   lines=[x for x in log_tail(rec) if x.strip()]
   if not lines[-1].startswith('SCORE '):os.kill(rec['pid'],signal.SIGCONT);continue
   try:boundaries=validate_boundaries(rec)
   except Exception:
    os.kill(rec['pid'],signal.SIGCONT);raise
   arc=ARC/jid;manifest,snap=recovery_integrity.snapshot(rec,arc,BASE);assert snap['safe_to_resume']
   event=dict(id=jid,old_pid=rec['pid'],old_start_ticks=rec['start_ticks'],old_argv=rec['argv'],old_started=rec['started'],stopped_at=time.time(),elapsed_old_process_seconds=time.time()-rec['started'],reason='User-authorized deferral scope; stopped after complete source scoring batch',last_score_line=lines[-1],length_defer_policy_sha256=sha(POLICY),resume_integrity_manifest=str(manifest),boundaries=boundaries,not_a_failure=True)
   dump(arc/'transition.json',event)
   os.kill(rec['pid'],signal.SIGTERM);os.kill(rec['pid'],signal.SIGCONT)
   for _ in range(600):
    if not rr.process_matches(rec['pid'],rec['argv'],rec['start_ticks']):break
    time.sleep(.05)
   assert not rr.process_matches(rec['pid'],rec['argv'],rec['start_ticks'])
   assert recovery_integrity.verify(manifest)['passed'];dump(arc/'old_job.json',rec)
   rec.update(status='scope_transition_pending',resume_integrity_manifest=str(manifest),scope_transition_history=rec.get('scope_transition_history',[])+[event]);rec.pop('returncode',None)
   dump(BASE/'jobs'/(jid+'.json'),rec);ledger.append(event);del left[jid]
   dump(ARC/'ledger.json',dict(length_defer_policy_sha256=sha(POLICY),started=started,events=ledger,remaining=list(left),failure_history_unchanged=True));print('TRANSITIONED',jid,flush=True)
  if left:time.sleep(.01)
 dump(ARC/'ledger.json',dict(length_defer_policy_sha256=sha(POLICY),started=started,finished=time.time(),events=ledger,remaining=[],failure_history_unchanged=True))
 log=(BASE/'logs/score_resume_scope_coordinator.log').open('a');p=subprocess.Popen([sys.executable,str(CODE/'run_score_resume.py')],cwd=ROOT,env={**os.environ,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 dump(ARC/'coordinator_after.json',dict(pid=p.pid,start_ticks=rr.start_ticks(p.pid),argv=[sys.executable,str(CODE/'run_score_resume.py')],coordinator_sha256=sha(CODE/'run_score_resume.py'),time=time.time()));print('NEW_COORDINATOR',p.pid,flush=True)
if __name__=='__main__':main()
