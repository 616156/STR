"""CPU-only adversarial checks for ownership and recovery; never starts model inference."""
from cap_common import *
import tempfile,subprocess,sys,types,fcntl
from unittest.mock import patch
from cap_locking import process_record,verified_alive,try_locks,parse_worker,config_scope
import resilient_scheduler as coordinator

def wait_until(fn,seconds=8):
 end=time.time()+seconds
 while time.time()<end:
  if fn():return
  time.sleep(.03)
 raise AssertionError('CPU simulation timed out')

results={}
with tempfile.TemporaryDirectory(prefix='capability_recovery_cpu_') as td:
 root=Path(td);proc=root/'proc';p=proc/'100';p.mkdir(parents=True);argv=[sys.executable,str(CODE/'runner.py'),'--model','gemma3_4b','--which','T','--phase','off'];(p/'cmdline').write_bytes(b'\0'.join(x.encode() for x in argv)+b'\0');(p/'environ').write_bytes(b'CUDA_VISIBLE_DEVICES=4\0');fields=['S']+['0']*18+['123'];(p/'stat').write_text('100 (python worker) '+' '.join(fields));record=process_record(100,proc);assert record['start_ticks']==123 and record['gpu']=='4' and record['argv']==argv and verified_alive(record,proc)
 fields[-1]='124';(p/'stat').write_text('100 (python worker) '+' '.join(fields));assert not verified_alive(record,proc)
 fields[-1]='123';(p/'stat').write_text('100 (python worker) '+' '.join(fields));(p/'cmdline').write_bytes(b'\0'.join(x.encode() for x in argv+['--seed','44'])+b'\0');assert not verified_alive(record,proc);results['pid_reuse_and_full_argv_changes_rejected']=True
 lockroot=root/'locks';held=try_locks(['one','two'],lockroot);assert held is not None;assert try_locks(['one'],lockroot) is None;assert try_locks(['another','two'],lockroot) is None
 free=try_locks(['another'],lockroot);assert free is not None
 for f in free+held:f.close()
 again=try_locks(['one','two'],lockroot);assert again is not None
 for f in again:f.close()
 results['overlap_mutual_exclusion_and_partial_claim_rollback']=True
 # The wrapper exits while its detached child retains the output lock.
 worker=root/'cpu_worker.py';ready=root/'ready';stop=root/'stop';script="""import sys,time,pathlib
sys.path.insert(0,sys.argv[1])
from cap_locking import try_locks
held=try_locks(['orphaned-worker-output'],pathlib.Path(sys.argv[2]));assert held is not None
pathlib.Path(sys.argv[3]).write_text('ready')
while not pathlib.Path(sys.argv[4]).exists():time.sleep(.05)
for f in held:f.close()
""";worker.write_text(script)
 childcmd=[sys.executable,str(worker),str(CODE),str(lockroot),str(ready),str(stop)]
 wrapper='import subprocess,sys,json; p=subprocess.Popen(json.loads(sys.argv[1]),start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); print(p.pid)'
 out=subprocess.check_output([sys.executable,'-c',wrapper,json.dumps(childcmd)],text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''});pid=int(out.strip())
 try:
  wait_until(ready.exists);assert try_locks(['orphaned-worker-output'],lockroot) is None;assert process_record(pid) is not None;results['worker_lock_survives_coordinator_parent_exit']=True
 finally:stop.touch()
 released=[]
 def acquired():
  locks=try_locks(['orphaned-worker-output'],lockroot)
  if locks is not None:released.extend(locks);return True
  return False
 wait_until(acquired)
 for f in released:f.close()
 results['worker_exit_releases_kernel_lock']=True
 jobs=[{'id':'A'},{'id':'B'},{'id':'C'}];records=[{'pid':123,'scope':['A']}]
 with patch.object(coordinator,'job_name',lambda j:j['id']),patch.object(coordinator,'job_scope',lambda j:[j['id']]):
  assert coordinator.choose(jobs,records,{4:[123],5:[]},[4,5],set())==[(5,jobs[1])]
  assert coordinator.choose(jobs,records,{4:[123],5:[999]},[4,5],set())==[]
  assert coordinator.choose(jobs,records,{5:[]},[5],{'B'},reverse=True)==[(5,jobs[2])]
 results['adopt_existing_output_and_respect_external_gpu_owners']=True
 # All existing dispatch jobs map to disjoint output scopes, so new locks do not serialize unrelated work.
 seen=set()
 for job in read(BASE/'job_matrix.json'):
  scope=set(config_scope(types.SimpleNamespace(**job,benchmarks='mmlu,gsm8k,ifeval',config=None)));assert scope and not seen.intersection(scope);seen.update(scope)
 assert len(seen)==771;results['all_63_jobs_exactly_partition_771_outputs']=True
 assert parse_worker(argv).model=='gemma3_4b';assert parse_worker([sys.executable,'-c','x'*100000]) is None;results['unrelated_long_command_ignored']=True
 dump(BASE/'pilots/recovery_coordinator_cpu_checks.json',{'time':time.time(),'cpu_only':True,'model_or_gpu_jobs_started':0,'checks':results,'all_passed':all(results.values())})
 print(json.dumps(results,indent=2))
