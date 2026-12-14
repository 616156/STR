"""CPU subprocess integration: bounded recovery, persistent quarantine, independent progress."""
from pathlib import Path
import tempfile,types,sys,time,json,hashlib,shutil
import resilient_scheduler as rs
from failure_policy import classify_failure,read_failure_window,recovery_decision,KNOWN_SDPA
from cap_common import BASE as REAL_BASE,dump

TRACE='Traceback (most recent call last):\n  File "transformers/integrations/sdpa_attention.py", line 92, in sdpa_attention_forward\n    scaled_dot_product_attention()\nRuntimeError: '+KNOWN_SDPA+'\n'
assert classify_failure(TRACE)=='known_sdpa_execution_error'
assert classify_failure(KNOWN_SDPA)=='unknown_or_external_exit'
assert classify_failure(TRACE+'Traceback (most recent call last):\nRuntimeError: NaN generation logits\n')=='numerical_failure'
assert classify_failure('Traceback (most recent call last):\ntorch.OutOfMemoryError: CUDA out of memory\n')=='cuda_oom_not_automatically_retried'
assert classify_failure(TRACE+'Traceback (most recent call last):\nValueError: malformed input\n')=='unknown_exception'
assert classify_failure(TRACE.replace('scaled_dot_product_attention()','NaN generation logits'))=='numerical_failure'
assert recovery_decision('known_sdpa_execution_error',0)=='retry_same_frozen_job_once'
assert recovery_decision('known_sdpa_execution_error',1)=='quarantine_job_continue_others'
assert recovery_decision('numerical_failure',0)=='quarantine_job_continue_others'
for message in ['positive infinity generation logits','no finite generation logits']:
 assert classify_failure('Traceback (most recent call last):\nRuntimeError: '+message+'\n')=='numerical_failure'
real_sleep=time.sleep;real_monotonic=time.monotonic;real_popen=rs.subprocess.Popen
class Drained(Exception):pass
with tempfile.TemporaryDirectory(prefix='cap_cpu_recovery_') as tmp:
 root=Path(tmp);code=root/'code';code.mkdir();(root/'logs').mkdir();rs.BASE=root;rs.CODE=code;rs.CONTROL=root/'control.json';rs.PYTHON=sys.executable
 original_code=Path(__file__).resolve().parent
 for name in ['resilient_scheduler.py','failure_policy.py']:shutil.copyfile(original_code/name,code/name)
 dump(root/'protocol.json',{'test':'CPU only'});dump(root/'generation_revision.json',{'test':'frozen batch fixture'})
 jobs=[{'model':m,'which':'T','seed':42,'phase':'a2'} for m in ['recover_once','repeat_failure','nan_failure','healthy']];dump(root/'job_matrix.json',jobs)
 fake='''import argparse,json,hashlib,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--which');p.add_argument('--seed');p.add_argument('--phase');a=p.parse_args();root=Path(__file__).parent.parent;d=root/'outputs'/a.model;d.mkdir(parents=True,exist_ok=True);count=d/'attempts';attempt=int(count.read_text())+1 if count.exists() else 1;count.write_text(str(attempt));pred=d/'predictions.jsonl'
if not pred.exists():pred.write_text('{"i":0}\\n')
time.sleep(.15)
if a.model=='repeat_failure' or a.model=='recover_once' and attempt==1:
 print(TRACE,flush=True);sys.exit(1)
if a.model=='nan_failure':
 print('Traceback (most recent call last):\\nRuntimeError: NaN generation logits',flush=True);sys.exit(1)
if len(pred.read_text().splitlines())<2:
 with pred.open('a') as f:f.write('{"i":1}\\n')
(d/'complete.json').write_text(json.dumps({'n':2,'predictions_sha256':hashlib.sha256(pred.read_bytes()).hexdigest()}))
'''
 (code/'runner.py').write_text('TRACE='+repr(TRACE)+'\n'+fake)
 rs.job_scope=lambda j:[str(root/'outputs'/j['model'])]
 rs.job_done=lambda j:(root/'outputs'/j['model']/'complete.json').exists()
 rs.legacy_schedulers=lambda:[]
 spawned=[]
 def popen(cmd,**kwargs):
  proc=real_popen(cmd,**kwargs);job={'model':cmd[cmd.index('--model')+1],'which':'T','seed':42,'phase':'a2'};spawned.append({'process':proc,'job':job,'gpu':int(kwargs['env']['CUDA_VISIBLE_DEVICES'])});return proc
 rs.subprocess.Popen=popen
 def records():
  return [{'pid':x['process'].pid,'start_ticks':x['process'].pid,'gpu':str(x['gpu']),'argv':[],'arguments':x['job'],'scope':rs.job_scope(x['job'])} for x in spawned if x['process'].poll() is None]
 rs.worker_records=records
 rs.gpu_occupants=lambda:{g:[x['process'].pid for x in spawned if x['gpu']==g and x['process'].poll() is None] for g in [4,5]}
 rs.verified_alive=lambda r:any(x['process'].pid==r['pid'] and x['process'].poll() is None for x in spawned)
 begun=real_monotonic()
 def pause(_):
  if (root/'queue_drained_pending_attention.json').exists():raise Drained()
  if real_monotonic()-begun>20:raise TimeoutError('CPU recovery simulation failed to drain')
  real_sleep(.01)
 rs.time.sleep=pause
 # Adopt a real already-running CPU worker, including its stdout offset, then recover it.
 manual_log=(root/'logs/adopted_recover_once.log').open('a')
 manual_cmd=[sys.executable,str(code/'runner.py'),'--model','recover_once','--which','T','--seed','42','--phase','a2']
 manual=real_popen(manual_cmd,stdout=manual_log,stderr=rs.subprocess.STDOUT,start_new_session=True)
 spawned.append({'process':manual,'job':jobs[0],'gpu':4})
 try:rs.run(types.SimpleNamespace(action='run',gpus='4,5',coexist=False))
 except Drained:pass
 else:raise AssertionError('Quarantined jobs must prevent full success marker')
 ledger=json.loads((root/'automatic_recovery_ledger.json').read_text());counts={m:int((root/'outputs'/m/'attempts').read_text()) for m in [j['model'] for j in jobs]}
 assert counts=={'recover_once':2,'repeat_failure':2,'nan_failure':1,'healthy':1},counts
 assert ledger['jobs']['recover_once_T_42_a2']['resolved']
 assert all(c['prefix_or_completed_hash_preserved'] for c in ledger['jobs']['recover_once_T_42_a2']['completion_integrity_checks'])
 assert ledger['jobs']['repeat_failure_T_42_a2']['quarantined']
 assert ledger['jobs']['nan_failure_T_42_a2']['quarantined']
 assert not (root/'scheduler_complete.json').exists()
 # Restart uses the persistent ledger: neither quarantined job is launched again.
 try:rs.run(types.SimpleNamespace(action='run',gpus='4,5',coexist=False))
 except Drained:pass
 assert {m:int((root/'outputs'/m/'attempts').read_text()) for m in counts}==counts
 p=root/'offset.log';p.write_text(TRACE);offset=p.stat().st_size
 with p.open('a') as f:f.write('Traceback (most recent call last):\nValueError: later unrelated failure\n')
 assert classify_failure(read_failure_window(p,offset))=='unknown_exception'
 manual_log.close()
 result={'time':time.time(),'all_passed':True,'CPU_only':True,'subprocess_attempts':counts,'checks':['exact known SDPA trace recognition','NaN/Inf-like finite-logit failures excluded','OOM excluded','later unknown exception overrides historical known trace','adopted running worker failure is detected from new stdout bytes','one retry succeeds without prefix loss','second known failure quarantined','unknown/numerical failure quarantined without retry','independent healthy job completes despite failures','quarantine and retry limit survive coordinator restart','incomplete quarantined matrix never marked complete','log offset prevents old failure from contaminating new attempt'],'automatic_recovery_event_count':sum(len(s['events']) for s in ledger['jobs'].values())}
 dump(REAL_BASE/'pilots/automatic_recovery_cpu_checks.json',result);print(json.dumps(result,indent=2))
