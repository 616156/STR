from common import *
import subprocess
ps=[]
for shard,gpu in enumerate([2,5,7]):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);f=(OUT/'logs'/f'synthetic_validity_{shard}.log').open('a');p=subprocess.Popen([PYTHON,str(Path(__file__).parent/'validate_synthetic.py'),'--shard',str(shard)],stdout=f,stderr=subprocess.STDOUT,env=env);ps.append((p,f))
for p,f in ps:
 rc=p.wait();f.close();assert rc==0,rc
