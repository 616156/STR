from common import *
import subprocess
stages=['run_protection_stage.py labels --judge qwen2 --gpus 2,5,7','prepare_protection_reviews.py labels','run_protection_stage.py labels --judge llama --gpus 2,5,7','protection_pairs.py','run_protection_stage.py pairs --judge qwen2','prepare_protection_reviews.py pairs','run_protection_stage.py pairs --judge llama','finalize_protection.py']
for stage in stages:
 key='protection_'+stage.replace('.py','').replace(' ','_').replace(',','_');done=OUT/'stage_done'/f'{key}.json'
 if done.exists():continue
 dump(OUT/'protection_pipeline_status.json',{'stage':stage,'state':'running'});log(stage);start=time.time();parts=stage.split()
 with (OUT/'logs'/f'{key}.log').open('a') as f:r=subprocess.run([PYTHON,str(Path(__file__).parent/parts[0])]+parts[1:],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:dump(OUT/'protection_pipeline_status.json',{'stage':stage,'state':'failed','exit_code':r.returncode});raise SystemExit(r.returncode)
 dump(done,{'seconds':time.time()-start,'exit_code':0})
dump(OUT/'protection_pipeline_status.json',{'state':'completed','summary':read(OUT/'protection/audit_summary.json')})
