from cap_common import *
import subprocess,sys,time
start=time.time();last=0;path=BASE/'scheduler_complete.json'
while True:
 if path.exists():
  result=read(path)
  if result.get('time',0)>start:
   assert not result['failures'],result
   break
 if time.time()-last>300:
  complete=len(list((BASE/'per_example').rglob('complete.json')));log(f'Waiting for complete matrix; completed evaluations={complete}');last=time.time()
 time.sleep(15)
env={**os.environ,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'}
for name in ['report.py','combine.py']:
 with (BASE/(name.replace('.py','')+'_final.log')).open('w') as f:subprocess.run([sys.executable,str(CODE/name)],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
audit=read(BASE/'completion_audit.json');assert not audit['missing'];dump(BASE/'capability_evaluations_complete.json',{'time':time.time(),'fixed_evaluations':audit['expected_fixed_evaluations'],'matched_extra_evaluations':audit['expected_matched_extra_evaluations'],'complete_evaluations':audit['complete'],'complete_examples':audit['complete_examples'],'report':str(BASE/'report.md'),'target_safety_join':read(BASE/'combined_integrity.json'),'all_benchmarks_full':True});log('CAPABILITY MATRIX COMPLETE; reports rebuilt')
