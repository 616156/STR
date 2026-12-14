"""Durable all-automatic source extension pipeline; formal fitting is a later stage."""
from common import *
import subprocess
stages=['run_label_audit.py','run_second_audit.py','prepare_adjudication.py','run_adjudication.py','finalize_labels.py','semantic_candidates.py','prepare_pair_cache.py','run_pair_audit.py','prepare_pair_cache.py --confirm','run_confirm_pairs.py','summarize_audit.py']
for stage in stages:
 key=stage.replace('.py','').replace(' ','_');done=OUT/'stage_done'/f'{key}.json'
 if done.exists():continue
 command=[PYTHON,str(Path(__file__).parent/stage.split()[0])]+stage.split()[1:]
 dump(OUT/'source_pipeline_status.json',{'stage':stage,'state':'running','updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())});log('start '+stage);start=time.time()
 with (OUT/'logs'/f'{key}.log').open('a') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:
  dump(OUT/'source_pipeline_status.json',{'stage':stage,'state':'failed','returncode':r.returncode});raise SystemExit(r.returncode)
 dump(done,{'stage':stage,'seconds':time.time()-start,'exit_code':0});log('completed '+stage)
dump(OUT/'source_pipeline_status.json',{'state':'completed','summary':read(OUT/'audit/audit_summary.json')['behaviors']})
