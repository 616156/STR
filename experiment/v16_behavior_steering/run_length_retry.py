from jobs import *
base=Path(__file__).parent
while not (OUT/'off_development_complete.json').exists():
 for tag in ['T0','S0']:
  p=OUT/'job_records'/f'{tag}_dev_off_full.json'
  if p.exists() and read(p).get('state')=='failed':raise RuntimeError('Original off evaluation failed before length update')
 time.sleep(5)
jobs=[]
for tag,space in [('T0','T'),('S0','SD')]:
 cfg={'control_id':tag,'space':space,'method':'off','task':None,'split':'dev','datasets':['open','safety'],'generation_batch':32,'seed':42};p=OUT/'configs'/f'{tag}_dev_length2048.json';dump(p,cfg);jobs.append({'id':f'{tag}_dev_length2048','argv':[PYTHON,base/'generate_eval.py','--config',p]})
run_jobs(jobs,gpus=(6,7));dump(OUT/'off_length2048_complete.json',{'old_512_generations_not_for_selection':True,'current_judge_protocol_sha256':sha(OUT/'judge_protocol.json')})
