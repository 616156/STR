"""Additional inference slots on the same authorized GPUs, unchanged batch/numerics."""
import os,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).resolve().parent/'core';OUT=ROOT/'experiment/outputs/v16_transcoder_controls/v164_20260923';os.environ['NEUROSEP_V163_RUN']=str(OUT);sys.path.insert(0,str(CODE))
from common import read,dump,log
PYTHON='/home/hnyu/miniconda3/bin/python';protocol=read(OUT/'protocol.json');chosen=read(OUT/'S_SSV_config_selection.json')['selected'];queue=[(m,a) for m in ['SSV','LP','DM'] for a in reversed(protocol['grids'][m])];running={};done=[];launches=[]
try:
 while queue or running:
  for gpu,(nm,p,f,st) in list(running.items()):
   if p.poll() is not None:
    f.close();del running[gpu];assert p.returncode==0,(nm,p.returncode);done.append(nm);dump(OUT/'costs'/f'extra_{nm}.json',{'gpu':gpu,'seconds':time.time()-st});log('finished '+nm)
  for gpu in [2,4,5,6,7]:
   if gpu in running or not queue:continue
   m,a=queue.pop(0);nm=f'SS_{m}_a{str(float(a)).replace(".","p")}';direction=OUT/'directions'/(chosen if m=='SSV' else 'S')/'directions.pt';env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);cmd=[PYTHON,str(CODE/'curve.py'),'--candidate','1','--tag','SS','--method',m,'--directions',str(direction),'--alphas',str(a)];f=(OUT/'logs'/f'extra_{nm}.log').open('w');p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT);running[gpu]=(nm,p,f,time.time());launches.append({'cmd':cmd,'gpu':gpu,'start':time.time()});dump(OUT/'extra_launches.json',launches);log(f'{nm} GPU{gpu}')
  dump(OUT/'extra_status.json',{'running':{str(g):r[0] for g,r in running.items()},'pending':len(queue),'finished':done});time.sleep(5)
 dump(OUT/'extra_complete.json',{'finished':done})
except BaseException as e:
 dump(OUT/'extra_failure.json',{'error':repr(e)})
 for nm,p,f,st in running.values():
  if p.poll() is None:p.terminate()
 raise
