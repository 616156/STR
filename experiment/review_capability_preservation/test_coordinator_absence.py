"""CPU subprocess checks for workers that exit while a coordinator is absent."""
from pathlib import Path
import tempfile,sys,subprocess,time,json
import resilient_scheduler as rs
from cap_common import BASE as REAL_BASE,dump,sha
from failure_policy import KNOWN_SDPA
TRACE='Traceback (most recent call last):\n  File "transformers/integrations/sdpa_attention.py", line 92, in sdpa_attention_forward\n    scaled_dot_product_attention()\nRuntimeError: '+KNOWN_SDPA+'\n'
with tempfile.TemporaryDirectory(prefix='cap_absence_cpu_') as tmp:
 root=Path(tmp);rs.BASE=root;rs.CODE=root;rs.job_scope=lambda j:[str(root/'outputs'/j['model'])]
 dump(root/'protocol.json',{'fixture':'no GPU'});dump(root/'generation_revision.json',{'fixture':'frozen'})
 runner=root/'fixture.py';runner.write_text('''from pathlib import Path
import sys,time,json,hashlib
root=Path(__file__).parent;model=sys.argv[1];out=root/'outputs'/model;out.mkdir(parents=True);p=out/'predictions.jsonl';p.write_text('{"i":0}\\n');time.sleep(2 if model=='alive' else .05)
if model=='known':print(TRACE,flush=True);sys.exit(1)
if model=='unknown':print('Traceback (most recent call last):\\nValueError: unexpected fixture exception',flush=True);sys.exit(1)
(out/'complete.json').write_text(json.dumps({'n':1,'predictions_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))
'''.replace('TRACE',repr(TRACE)))
 jobs=[{'model':m,'which':'T','seed':42,'phase':'a2'} for m in ['known','unknown','completed','alive']];children=[];prior=[]
 for j in jobs:
  path=root/(j['model']+'.log');path.write_text(TRACE if j['model']=='unknown' else 'old log prefix\n');offset=path.stat().st_size;handle=path.open('a');proc=subprocess.Popen([sys.executable,str(runner),j['model']],stdout=handle,stderr=subprocess.STDOUT)
  children.append((j,proc,handle));prior.append({'pid':proc.pid,'job':j,'gpu':4,'log_path':str(path),'log_start_offset':offset})
 for j,proc,handle in children:
  if j['model']!='alive':proc.wait();handle.flush()
 alive=children[-1][1];records=[{'pid':alive.pid,'start_ticks':alive.pid,'arguments':jobs[-1],'scope':rs.job_scope(jobs[-1]),'gpu':'4'}]
 previous={'run_id':'dead_coordinator_fixture','launched_workers':prior};ledger={'jobs':{}}
 adopted=rs.reconcile_previous_status(previous,ledger,jobs,records,'cpu_first')
 known=ledger['jobs']['known_T_42_a2'];unknown=ledger['jobs']['unknown_T_42_a2']
 assert known['scheduled_automatic_retries']==1 and known['pending_automatic_retry']
 assert unknown['quarantined'] and unknown['manual_review_required'] and unknown['last_classification']=='unknown_exception'
 assert 'completed_T_42_a2' not in ledger['jobs']
 assert adopted[(alive.pid,alive.pid)]['failure_log_start_offset']==prior[-1]['log_start_offset']
 count=sum(len(s['events']) for s in ledger['jobs'].values());rs.reconcile_previous_status(previous,ledger,jobs,records,'cpu_second');assert sum(len(s['events']) for s in ledger['jobs'].values())==count==2
 for j,proc,handle in children:proc.wait();handle.close()
 result={'time':time.time(),'all_passed':True,'CPU_only':True,'checks':['known SDPA after coordinator absence gets one persistent retry','unknown exit after coordinator absence quarantined without retry','old SDPA traceback excluded by original offset','completion during coordinator absence is accepted','healthy existing worker adopted without restarting and original offset preserved','replaying old coordinator snapshot cannot double-count failure or grant another retry']}
 dump(REAL_BASE/'pilots/coordinator_absence_cpu_checks.json',result);print(json.dumps(result,indent=2))
