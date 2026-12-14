"""Run one model/target fit, target evaluation, and safety generation resumably."""
import argparse,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep');PY='/home/hnyu/miniconda3/bin/python'
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--task',required=True);p.add_argument('--gpu',type=int,required=True)
a=p.parse_args();base=ROOT/'experiment/outputs/reviewer_w78h_transfer_20261110'
folder=base/'pipelines'/a.model/a.task;folder.mkdir(parents=True,exist_ok=True)
def dump(x):
 dest=folder/'state.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(dest)
state=dict(model=a.model,task=a.task,gpu=a.gpu,pid=os.getpid(),started=time.time(),status='running',stages=[])
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(a.gpu),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
commands=[('fit_target',[PY,str(ROOT/'experiment/reviewer_w78h_runtime/target_worker.py'),'--model',a.model,'--task',a.task,'--base',str(base),'--mode','fit-target']),('safety_generation',[PY,str(ROOT/'experiment/reviewer_w78h_orchestrate/generate_safety.py'),'--model',a.model,'--task',a.task,'--base',str(base),'--batch','64'])]
for name,command in commands:
 stage=dict(name=name,command=command,started=time.time(),status='running');state['stages'].append(stage);dump(state)
 with (folder/f'{name}.log').open('a') as log:
  child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  stage['pid']=child.pid;dump(state)
  while child.poll() is None:
   state['last_heartbeat']=time.time();dump(state);time.sleep(15)
 stage.update(returncode=child.returncode,finished=time.time(),status='complete' if child.returncode==0 else 'failed');dump(state)
 if child.returncode!=0:
  state['status']='failed';dump(state);raise SystemExit(child.returncode)
state.update(status='complete',finished=time.time());dump(state)
print(json.dumps(state))
