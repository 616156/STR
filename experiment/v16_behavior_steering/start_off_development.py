from jobs import *
base=Path(__file__).parent;jobs=[]
for control,space in [('T0','T'),('S0','SD')]:
 cfg={'control_id':control,'space':space,'method':'off','task':None,'split':'dev','datasets':['mcq','open','safety','math','quality'],'generation_batch':32,'seed':42};path=OUT/'configs'/f'{control}_dev.json';dump(path,cfg);jobs.append({'id':f'{control}_dev_off_full','argv':[PYTHON,base/'generate_eval.py','--config',path]})
run_jobs(jobs,gpus=(6,7));dump(OUT/'off_development_complete.json',{'formal_test_started':False})
