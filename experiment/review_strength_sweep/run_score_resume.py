"""Nov9 resource-only scoring recovery; immutable generation; exclusive bounded queue."""
from prepare import *
import os,sys,time,subprocess,hashlib
import run_recovery as rr
import tail_tasks
import recovery_integrity
from defer_policy import POLICY,counts,deferred
from judge_revision import settings,batch_size,revision_metadata,score_directory
PYTHON=rr.PYTHON
EVID=BASE/'recovery/judge_oom_20261109'

def fingerprint_check():
 result=[]
 for x in read(EVID/'snapshot.json')['files']:
  p=Path(x['path'])
  with p.open('rb') as f:got=hashlib.sha256(f.read(x['bytes'])).hexdigest()
  ok=got==x['sha256'] and (not x['complete'] or p.stat().st_size==x['bytes'])
  result.append(dict(path=str(p),passed=ok,original_bytes=x['bytes'],current_bytes=p.stat().st_size))
 assert all(x['passed'] for x in result),'Previous valid scores changed'
 dump(EVID/'continuity.json',dict(passed=True,time=time.time(),files=result));return True

def resolve_old_quarantines():
 for q in (BASE/'quarantined_jobs').glob('tail_score_*.json'):
  old=read(q);job=old['job']
  if not tail_tasks.strict_complete(job):continue
  fingerprint_check();by_split={split:counts([r for cfg in tail_tasks.configurations(job) for r in rows(score_directory(job['model'])/split/(cfg['control_id']+'.jsonl'))]) for split in ['dev','test']};total={k:sum(c[k] for c in by_split.values()) for k in ['judged_n','deferred_long_n','judge_unknown_n']};has_deferred=total['deferred_long_n']>0
  resolution=dict(original=old,resolved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),resolution_status='superseded_by_authorized_scope_with_deferred' if has_deferred else 'superseded_by_verified_complete_judgments',resolution=('Operational quarantine closed after authorized-scope records completed; user-deferred long rows remain scientifically unjudged; original failure and old prefixes retained' if has_deferred else 'Selected primary version has complete verified actual judgments; original failure and old prefixes retained'),scope_counts_by_split=by_split,**total,length_defer_policy_sha256=sha(POLICY),judge_runtime_revision=revision_metadata(job['model']),source_quarantine_sha256=sha(q))
  dump(BASE/'resolved_quarantines'/q.name,resolution)
  jp=BASE/'jobs'/q.name;rec=read(jp);rec.update(status='resolved',resolved_by='run_score_resume',resolved_record=str(BASE/'resolved_quarantines'/q.name));dump(jp,rec)
  q.unlink();rr.log('RESOLVED '+job['id'])

def complete(j):
 if j['kind']=='main':return tail_tasks.strict_complete(j)
 p=BASE/j['model']/'batch_sensitivity_summary.json'
 if not p.exists():return False
 vals=read(p)
 if len(vals)!=6:return False
 for c in vals:
  f=BASE/j['model']/'batch_sensitivity'/c['control_id']/'paired_judge_deferred.json'
  if not f.exists():return False
  r=read(f)
  if r.get('length_defer_policy_sha256')!=sha(POLICY) or r['judge_batch']!=batch_size(j['model']) or any(r.get(k)!=v for k,v in revision_metadata(j['model']).items()) or len(r['batch32'])!=32 or len(r['primary'])!=32:return False
 return True

def jobs():
 result=[];models=list(read(BASE/'models.json'))
 for shard in range(8):
  for model in ['llama31_8b','gemma3_12b','gemma3_4b']:
   if model=='gemma3_4b' and shard>=5:continue
   j=dict(id=f"{'score_b32' if model=='gemma3_4b' else 'score_resource'}_{model}_{shard}",kind='main',model=model,stage='scoring_resource_resume',argv=[PYTHON,str(CODE/'score_deferred.py'),'--model',model,'--shard',str(shard),'--shards','8'])
   j['expected_output_keys']=tail_tasks.output_keys(j);result.append(j)
 for shard in [5,13,21,6,14,22,7,15,23]:
  j=dict(id=f'score_b32_gemma3_4b_{shard}_of24',kind='main',model='gemma3_4b',stage='scoring_resource_resume',argv=[PYTHON,str(CODE/'score_deferred.py'),'--model','gemma3_4b','--shard',str(shard),'--shards','24'])
  j['expected_output_keys']=tail_tasks.output_keys(j);result.append(j)
 for model in models:result.append(dict(id=f'judge_sensitivity_resource_{model}',kind='sensitivity_judge',model=model,stage='sensitivity_scoring',expected_output_keys=[f'sensitivity_judge/{model}'],argv=[PYTHON,str(CODE/'sensitivity_score_deferred.py'),'--model',model]))
 for j in result:
  j['required_gpus']=1;j['estimated_gpu_seconds']=(15*60 if j['kind']!='main' else (45*60 if j['id'].endswith('_of24') else {'gemma3_4b':135*60,'gemma3_12b':95*60,'llama31_8b':60*60}[j['model']]))
 return result

def occupied(active):return {g for _,_,r in active.values() for g in r.get('gpus',[r['gpu']])}
def free_resources(active):
 pool=read(BASE/'gpu_pool.json');pairs=pool.get('judge_gpu_pairs',[]);flat=[int(g) for pair in pairs for g in pair]
 assert all(len(p)==2 and len(set(p))==2 for p in pairs) and len(flat)==len(set(flat)) and not set(flat).intersection(pool['gpus'])
 used=occupied(active);resources=[[g] for g in rr.available() if g not in used]
 if pairs:
  probe=EVID/'pair_probe_pass.json'
  if not probe.exists() or not read(probe)['passed']:return resources
  assert sha(CODE/'score_two_gpu.py')==read(probe)['wrapper_sha256']
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
  uuids={line.split(',')[0].strip() for line in apps.split('\n') if line.strip()}
  status=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
  free={int(p[0]) for line in status.split('\n') if line.strip() and (p:=[v.strip() for v in line.split(',')]) and p[1] not in uuids and int(p[2])<1024}
  resources.extend(list(pair) for pair in pairs if set(pair)<=free and not set(pair).intersection(used))
 return resources

def main():
 lock=rr.ensure_single_scheduler();fingerprint_check();tasks=jobs();active={};pending=[]
 # No generation job is dispatched here. Exact frozen model/rubric/code identities remain asserted.
 frozen=read(BASE/'test_lock.json');assert sha(CODE/'score_worker.py')==frozen['code_hashes'][str(CODE/'score_worker.py')]
 for j in tasks:
  p=BASE/'jobs'/(j['id']+'.json')
  if complete(j):continue
  if (BASE/'quarantined_jobs'/(j['id']+'.json')).exists():continue
  if p.exists():
   rec=read(p)
   if rec.get('status')=='scope_transition_pending':
    j['resume_after_scope_transition']=True;j['resume_integrity_manifest']=rec['resume_integrity_manifest'];j['scope_transition_history']=rec.get('scope_transition_history',[])
   if rec.get('status')=='running' and rr.process_matches(rec['pid'],rec['argv'],rec['start_ticks']):
    assert not set(rec.get('gpus',[rec['gpu']])).intersection(occupied(active));active[rec['gpu']]=(None,None,rec);continue
   if rec.get('status')=='running':
    rec.update(status='failed',returncode=1,failure_reason='process disappeared with incomplete artifacts');rr.normalize_failed_record(rec,rec['failure_reason']);dump(p,rec)
   if rec.get('status') in ['failed','retry_pending']:
    if len(rec.get('attempt_history',[]))>=3 or not rr.retryable_sdpa(rec):dump(BASE/'quarantined_jobs'/p.name,dict(job=rec,reason='Persisted failed attempt needs inspection',time=time.time()));continue
    j['attempt_history']=rec['attempt_history']
    if rec.get('resume_integrity_manifest'):j['resume_integrity_manifest']=rec['resume_integrity_manifest']
  pending.append(j)
 dump(EVID/'resume_plan.json',dict(time=time.time(),jobs=tasks,wrapper_sha256=sha(CODE/'score_resources.py'),two_gpu_wrapper_sha256=sha(CODE/'score_two_gpu.py'),coordinator_sha256=sha(Path(__file__)),scientific_changes='Explicit uniform4B judge batch32 plus user-authorized uncached >4096 token deferral; targets/generated responses unchanged',length_defer_policy_sha256=sha(POLICY),allocator='expandable_segments:True',generation_immutable=True,max_attempts=3,retry='SDPA fresh-process only; OOM or unknown -> quarantine',all8_gpu_authorized=True))
 dump(BASE/'CURRENT_RUN.json',dict(status='running',stage='scoring_resource_resume',length_defer_policy_sha256=sha(POLICY),pid=os.getpid(),start_ticks=rr.start_ticks(os.getpid()),argv=[sys.executable,*sys.argv],started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),recovery_evidence=str(EVID),gpu_pool=str(BASE/'gpu_pool.json'),generation_complete=600,prior_failure_history_retained=True))
 last=0
 while pending or active:
  if (BASE/'STOP_REQUESTED.json').exists():raise RuntimeError('Explicit stop requested')
  for cards in free_resources(active):
   gpu=cards[0]
   if set(cards).intersection(occupied(active)):continue
   candidates=[j for j in pending if j['required_gpus']==len(cards) and (j['model']!='gemma3_4b' or ((BASE/'judge_runtime_revision.json').exists() and (EVID/'batch32_bridge_summary.json').exists()))]
   if not candidates:continue
   candidates.sort(key=lambda j:(not j.get('resume_after_scope_transition',False),-j['estimated_gpu_seconds'],j['id']))
   j=candidates[0];pending.remove(j)
   owned={k for _,_,r in active.values() for k in r['expected_output_keys']};assert not owned.intersection(j['expected_output_keys'])
   assert sha(CODE/'score_resources.py')==read(EVID/'resume_plan.json')['wrapper_sha256']
   if j.get('resume_integrity_manifest'):assert recovery_integrity.verify(j['resume_integrity_manifest'])['passed']
   logpath=BASE/'logs'/(j['id']+'.log');offset=logpath.stat().st_size if logpath.exists() else 0;f=logpath.open('a')
   env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(map(str,cards)),'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','PYTORCH_ALLOC_CONF':'expandable_segments:True','CUDNN_LOGLEVEL_DBG':'1','CUDNN_LOGDEST_DBG':'stderr'}
   proc=subprocess.Popen(j['argv'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   rec=dict(**j,gpu=gpu,gpus=cards,pid=proc.pid,start_ticks=rr.start_ticks(proc.pid),status='running',started=time.time(),log_offset=offset,resource_environment={k:env[k] for k in ['PYTORCH_ALLOC_CONF','CUDNN_LOGLEVEL_DBG','CUDNN_LOGDEST_DBG']})
   dump(BASE/'jobs'/(j['id']+'.json'),rec);active[gpu]=(proc,f,rec);rr.log('START '+j['id']+' GPU'+str(gpu))
  for gpu,(proc,f,rec) in list(active.items()):
   if proc is None:
    if rr.process_matches(rec['pid'],rec['argv'],rec['start_ticks']):continue
    rc=0 if complete(rec) else 1
   else:rc=proc.poll()
   if rc is None:continue
   if f is not None:f.close()
   ok=rc==0 and complete(rec)
   rec.update(returncode=0 if ok else rc or 1,status='complete' if ok else 'failed',seconds=time.time()-rec['started'])
   del active[gpu]
   if ok:
    fingerprint_check()
    if rec.get('resume_integrity_manifest'):assert recovery_integrity.verify(rec['resume_integrity_manifest'])['passed']
    resolve_old_quarantines()
   else:
    rr.normalize_failed_record(rec,'Process failure or missing strict complete artifacts');archive=EVID/('failure_'+str(time.time_ns()));dump(archive/'job.json',rec);(archive/'log_tail.txt').write_text(rr.current_attempt_log(rec))
    if rr.retryable_sdpa(rec) and len(rec['attempt_history'])<3:
     fingerprint_check();manifest,integrity=recovery_integrity.snapshot(rec,archive,BASE);assert integrity['safe_to_resume'];rec['resume_integrity_manifest']=str(manifest);j=next(dict(x) for x in tasks if x['id']==rec['id']);j['attempt_history']=rec['attempt_history'];j['resume_integrity_manifest']=str(manifest);j['scope_transition_history']=rec.get('scope_transition_history',[]);pending.append(j);rec['status']='retry_pending'
    else:dump(BASE/'quarantined_jobs'/(rec['id']+'.json'),dict(job=rec,reason='Unclassified/OOM error or retry budget exhausted; no scientific fallback applied',time=time.time()))
   dump(BASE/'jobs'/(rec['id']+'.json'),rec);rr.log('EXIT '+str(rec['returncode'])+' '+rec['id'])
  dump(BASE/'queue_status.json',dict(stage='scoring_resource_resume',pending=len(pending),active={str(g):r for g,(_,_,r) in active.items()},time=time.time()))
  if time.time()-last>60:rr.log(f'scoring pending{len(pending)} active{len(active)}');last=time.time()
  if pending or active:time.sleep(5)
 resolve_old_quarantines();fingerprint_check()
 assert all(complete(j) for j in tasks),'Incomplete scoring tasks retained for inspection'
 assert not list((BASE/'quarantined_jobs').glob('*.json')),'Unresolved quarantines'
 # Formal original shard acceptance is independent of the smaller runtime task units.
 formal=[]
 for model in read(BASE/'models.json'):
  for shard in range(4):
   j=dict(id=f'score_{model}_{shard}',model=model,argv=[PYTHON,str(CODE/'score_deferred.py'),'--model',model,'--shard',str(shard),'--shards','4'])
   assert tail_tasks.strict_complete(j);formal.append(dict(**j,passed=True))
 dump(EVID/'formal_shard_acceptance.json',dict(time=time.time(),all_passed=True,length_defer_policy_sha256=sha(POLICY),completion_scope='authorized_scope_complete_with_deferred',shards=formal))
 dump(BASE/'queue_status.json',dict(stage='report',pending=0,active={},time=time.time()))
 subprocess.run([PYTHON,str(CODE/'report.py')],cwd=ROOT,env={**os.environ,'OPENBLAS_NUM_THREADS':'4'},check=True)
 dump(BASE/'queue_status.json',dict(stage='complete',pending=0,active={},time=time.time()));dump(BASE/'CURRENT_RUN.json',dict(status='complete',completion_scope='authorized_scope_complete_with_deferred',length_defer_policy_sha256=sha(POLICY),completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),report=str(BASE/'report.md'),recovery_evidence=str(EVID)));rr.log('COMPLETE')
if __name__=='__main__':main()
