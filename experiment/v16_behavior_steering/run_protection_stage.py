from common import *
import argparse,subprocess
p=argparse.ArgumentParser();p.add_argument('stage',choices=['labels','pairs']);p.add_argument('--judge',required=True);p.add_argument('--gpus',default='2,3,4,5,6,7');a=p.parse_args();gpus=[int(x) for x in a.gpus.split(',')];assert set(gpus)<=set(range(2,8));script='audit_protection.py' if a.stage=='labels' else 'audit_protection_pairs.py';ps=[]
for shard,gpu in enumerate(gpus):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);f=(OUT/'logs'/f'protection_{a.stage}_{a.judge}_{shard}.log').open('a');p=subprocess.Popen([PYTHON,str(Path(__file__).parent/script),'--judge',a.judge,'--shard',str(shard),'--shards',str(len(gpus))],stdout=f,stderr=subprocess.STDOUT,env=env);ps.append((p,f))
for p,f in ps:
 rc=p.wait();f.close();assert rc==0,rc
