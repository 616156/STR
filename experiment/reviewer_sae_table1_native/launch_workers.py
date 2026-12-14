"""Durable sequential jobs; one worker per reserved GPU, no shell interpolation."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path('/home/hnyu/NeuroSep');CODE=ROOT/'experiment/reviewer_sae_table1_native';BASE=ROOT/'experiment/outputs/reviewer_sae_table1_native_20261112';PY='/home/hnyu/miniconda3/bin/python'
MODELS=['gemma3_4b','llama31_8b','gemma3_12b']
JOBS={}
for i,model in enumerate(MODELS):
 JOBS[f'ssv_{model}']=(i,[['fit_ssv.py','--model',model,'--micro','8'],['evaluate.py','--model',model,'--method','SAE-SSV']])
 JOBS[f'ts_{model}']=(i+3,[['fit_ts.py','--generate','--model',model],['fit_ts.py','--select','--model',model,'--watch'],['evaluate.py','--model',model,'--method','SAE-TS']])
import hashlib
ph=hashlib.sha256((BASE/'protocol.json').read_bytes()).hexdigest()
JOBS['coherence']=(6,[['coherence_judge.py','--watch']]);JOBS['safety_judge']=(7,[['judge.py','--protocol-sha',ph,'--watch']])
L=BASE/'logs';L.mkdir(exist_ok=True)
if len(sys.argv)>1:
 name=sys.argv[1];gpu,commands=JOBS[name]
 for cmd in commands:
  print(time.strftime('%H:%M:%S'),'START',name,cmd,flush=True)
  env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTHONUNBUFFERED':'1','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
  result=subprocess.run([PY,str(CODE/cmd[0]),*cmd[1:]],cwd=ROOT,env=env)
  print(time.strftime('%H:%M:%S'),'END',name,cmd[0],result.returncode,flush=True)
  if result.returncode:
   (L/(name+'.exit.json')).write_text(json.dumps({'exit_code':result.returncode,'command':cmd,'time':time.time()}));sys.exit(result.returncode)
 (L/(name+'.exit.json')).write_text(json.dumps({'exit_code':0,'time':time.time()}))
else:
 manifest={}
 for name,(gpu,commands) in JOBS.items():
  log=L/(name+'.log')
  assert not log.exists(),('Do not duplicate launched worker',name)
  with log.open('w') as f:p=subprocess.Popen([PY,str(Path(__file__).resolve()),name],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  manifest[name]={'pid':p.pid,'gpu':gpu,'commands':commands,'log':str(log)}
 (BASE/'worker_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
