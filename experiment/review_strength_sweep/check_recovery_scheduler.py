"""CPU-only failure simulation for the recovery coordinator; never launches a GPU worker."""
import tempfile,json,hashlib,sys
from pathlib import Path
import run_recovery as r
original_base=r.BASE
# Fingerprint I/O has separate byte-preservation tests; coordinator simulations use no GPU artifacts.
r.recovery_integrity.snapshot=lambda rec,archive,base:(archive/'fixture.json',{'safe_to_resume':True})
r.recovery_integrity.verify=lambda path:{'passed':True,'errors':[]}
checks=[]
def fixture(specs):
 b=Path(tempfile.mkdtemp(prefix='strength_recovery_check_'));(b/'logs').mkdir();(b/'jobs').mkdir();r.BASE=b;r.available=lambda:[0];r.start_ticks=lambda pid:pid+100;r.time.sleep=lambda n:None
 r.dump(b/'recovery_current.json',{'wrapper_sha256':r.sha(r.CODE/'worker_resources.py')});done=set();calls=[]
 class FakeProcess:
  def __init__(self,argv,**kw):
   name=argv[-1];spec=specs[name].pop(0);self.pid=1000+len(calls);self.rc=spec['rc'];calls.append((name,argv));kw['stdout'].write(spec.get('log','')+'\n');kw['stdout'].flush()
   if spec.get('complete'):done.add(name)
  def poll(self):return self.rc
 r.subprocess.Popen=FakeProcess;r.artifacts_complete=lambda rec:rec['id'] in done
 return b,done,calls

def job(name):return dict(id=name,model='fake',argv=['/fake/worker_resources.py',name])
def run(js):
 try:r.runjobs(js,'simulation')
 except RuntimeError as e:
  assert 'quarantined jobs require inspection' in str(e),str(e)

sdpa='Traceback (most recent call last):\nRuntimeError: Expected mha_graph.execute(handle).is_good() to be true, but got false.'
b,done,calls=fixture({'mixed':[{'rc':1,'log':'Traceback (most recent call last):\nValueError: new unrelated failure'}]});(b/'logs/mixed.log').write_text(sdpa+'\n');run([job('mixed')]);assert len(calls)==1 and (b/'quarantined_jobs/mixed.json').exists();assert not r.retryable_sdpa(r.read(b/'jobs/mixed.json'));checks.append('historical SDPA excluded by per-attempt byte offset')
b,done,calls=fixture({'stuck':[],'other':[{'rc':0,'complete':True}]});rec=dict(**job('stuck'),status='failed',returncode=1,attempt_history=[{'returncode':1}]*3,attempt_history_includes_current_failure=True,log_offset=0);r.dump(b/'jobs/stuck.json',rec);(b/'logs/stuck.log').write_text(sdpa);run([job('stuck'),job('other')]);assert [c[0] for c in calls]==['other'];run([job('stuck'),job('other')]);assert [c[0] for c in calls]==['other'];checks.append('retry budget persists across restart and quarantined job never redispatched; independent job completes')
b,done,calls=fixture({'missing':[{'rc':0,'complete':False}],'ok':[{'rc':0,'complete':True}]});run([job('missing'),job('ok')]);assert r.read(b/'jobs/missing.json')['returncode']==1 and r.read(b/'jobs/ok.json')['returncode']==0;checks.append('returncode0 without artifacts quarantined while other job continues')
b,done,calls=fixture({'retry':[{'rc':1,'log':sdpa},{'rc':1,'log':sdpa},{'rc':1,'log':sdpa}],'ok':[{'rc':0,'complete':True}]});run([job('retry'),job('ok')]);assert len([c for c in calls if c[0]=='retry'])==3 and len(r.read(b/'jobs/retry.json')['attempt_history'])==3;run([job('retry'),job('ok')]);assert len(calls)==4;checks.append('exactly three total attempts, no extra attempt on coordinator restart')
old=dict(id='retry',argv=['/old/worker.py','--alpha','8'],attempt_history=[{'returncode':1}],failure_reason='SDPA');canonical=dict(id='retry',argv=['/new/worker_resources.py','--alpha','8']);new=r.retry_job(canonical,old);assert new['argv']==canonical['argv'] and new['retry_source_argv']==old['argv'];checks.append('adopted original worker retries through resource wrapper with scientific arguments unchanged')
result=dict(passed=True,checks=checks,tests_are_CPU_only=True,scheduler_sha256=r.sha(Path(r.__file__)),wrapper_sha256=r.sha(r.CODE/'worker_resources.py'));r.dump(original_base/'recovery_scheduler_checks.json',result);print(json.dumps(result,indent=2))
