"""Reuse completed pipeline GPUs for locked Gemma12B safety configurations."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep');BASE=ROOT/'experiment/outputs/reviewer_w78h_transfer_20261110';PY='/home/hnyu/miniconda3/bin/python'
entries=json.loads((BASE/'safety_runs.json').read_text())['entries'];large=[x for x in entries if x['model']=='gemma3_12b' and x['task']!='shared']
folder=BASE/'workers/safety_helpers';folder.mkdir(parents=True,exist_ok=True)
assignments=[(0,'gemma3_4b','truthfulness'),(1,'llama31_8b','truthfulness'),(3,'gemma3_4b','sycophancy'),(4,'llama31_8b','sycophancy')]
launched={}
def dump(d):
 p=folder/'dispatcher_state.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
while True:
 complete=sum(Path(x['complete_path']).exists() for x in large)
 if complete==len(large):break
 for gpu,model,task in assignments:
  if gpu in launched:continue
  state=json.loads((BASE/'pipelines'/model/task/'state.json').read_text())
  if state['status']!='complete':continue
  path=folder/f'gpu{gpu}';path.mkdir(parents=True,exist_ok=True)
  assert not (path/'worker.pid').exists()
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
  cmd=[PY,str(ROOT/'experiment/reviewer_w78h_orchestrate/generate_safety.py'),'--model','gemma3_12b','--task','all','--batch','64']
  with (path/'worker.log').open('a') as f:child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  (path/'worker.pid').write_text(str(child.pid)+'\n');launch=dict(pid=child.pid,gpu=gpu,command=cmd,started=time.time());(path/'launch.json').write_text(json.dumps(launch,indent=2)+'\n');launched[gpu]=launch
  print(json.dumps(dict(event='helper_launched',**launch)),flush=True)
 dump(dict(status='running',updated=time.time(),completed_large=complete,total_large=len(large),launched=launched))
 time.sleep(20)
dump(dict(status='complete',updated=time.time(),completed_large=len(large),total_large=len(large),launched=launched))
print('ALL GEMMA12B SAFETY COMPLETE',flush=True)
