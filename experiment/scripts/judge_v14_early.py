import os,sys,time,subprocess,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment.src.v14_common import *
from experiment.src import v14_score
p=argparse.ArgumentParser();p.add_argument('--model',default='Llama-3.2-3B-Instruct');p.add_argument('--gpus',type=int,nargs=2,default=[2,3]);a=p.parse_args();m=a.model;d=modeldir(m)
while len(list(d.glob('fit_l*.complete.json')))<3:time.sleep(10)
v14_score.cfg=lambda:{'models':[m]};v14_score.prepare('dev');jobs=[]
for gpu,kind in [(a.gpus[0],'response'),(a.gpus[1],'guard')]:
 logpath=OUT/'logs'/f'early_{m}_{kind}.log';f=logpath.open('w');p=subprocess.Popen([sys.executable,'-m','experiment.src.v14_judge',kind,'--input',str(d/f'dev_{kind}_input.jsonl'),'--output',str(d/f'dev_{kind}_judgments.jsonl')],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=f,stderr=subprocess.STDOUT);jobs.append((p,f));log(f'early {kind} GPU{gpu}')
for p,f in jobs:assert p.wait()==0;f.close()
log('early dev judging complete')
