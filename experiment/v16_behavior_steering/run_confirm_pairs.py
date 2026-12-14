import subprocess
from common import *
ps=[]
for shard,gpu in enumerate(range(2,8)):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);f=(OUT/'logs'/f'confirm_pairs_{shard}.log').open('w');p=subprocess.Popen([PYTHON,str(Path(__file__).parent/'confirm_pairs.py'),'--shard',str(shard)],stdout=f,stderr=subprocess.STDOUT,env=env);ps.append((p,f))
for p,f in ps:
 rc=p.wait();f.close();assert rc==0,rc
log('all label audits complete')
