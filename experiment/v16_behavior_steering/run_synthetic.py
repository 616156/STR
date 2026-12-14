from common import *
import argparse,subprocess
p=argparse.ArgumentParser();p.add_argument('--task',required=True,choices=['corrigibility','shutdown_acceptance']);a=p.parse_args();ps=[]
for shard,gpu in enumerate(range(2,8)):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);f=(OUT/'logs'/f'synthetic_{a.task}_{shard}.log').open('a');p=subprocess.Popen([PYTHON,str(Path(__file__).parent/'generate_supplement.py'),'--task',a.task,'--shard',str(shard)],stdout=f,stderr=subprocess.STDOUT,env=env);ps.append((p,f))
for p,f in ps:
 rc=p.wait();f.close();assert rc==0,rc
log('synthetic candidate generation complete; not validated test data')
