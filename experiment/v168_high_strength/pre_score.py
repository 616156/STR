"""Overlap one scoring configuration per idle GPU with the final generation tail.
Pause only the parent dispatcher (not its independent GPU workers) to exclude
concurrent scoring launches. Always resume it after these scorers finish.
"""
from run import *
import argparse

def main():
 a=argparse.ArgumentParser();a.add_argument('--dispatcher',type=int,required=True);args=a.parse_args()
 q=read(BASE/'queue_status.json');assert q['stage']=='generation' and q['pending']==0
 assert 'v168_high_strength/run.py' in Path(f'/proc/{args.dispatcher}/cmdline').read_text().replace('\x00',' ')
 os.kill(args.dispatcher,signal.SIGSTOP)
 children=[]
 try:
  q=read(BASE/'queue_status.json');assert q['stage']=='generation' and q['pending']==0
  models=read(BASE/'models.json');m=models['gemma3_12b'];out=Path(m['out']);verify_model(m)
  cfgs=[read(out/'configs'/(cid+'.json')) for cid in read(out/'evaluation_plan.json')['new_test_configs'] if not (out/'scores/test'/(cid+'.complete.json')).exists()]
  for gpu,cfg in zip(available(),cfgs):
   cid=cfg['control_id'];assert (out/'evaluations/test'/cid/'complete.json').exists()
   manifest=out/'pre_score_manifests'/(cid+'.json');dump(manifest,{'configs':[cfg],'split':'test'})
   argv=[PYTHON,str(Path(m['code'])/'score.py'),'--manifest',str(manifest)]
   env=os.environ.copy();env.update(m['env']);env['CUDA_VISIBLE_DEVICES']=str(gpu)
   record={'id':'pre_score_'+cid,'model':'gemma3_12b','gpu':gpu,'argv':argv,'started':time.time(),'state':'running'}
   f=(BASE/'logs'/('pre_score_'+cid+'.log')).open('a')
   p=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   record['pid']=p.pid;dump(BASE/'pre_score_jobs'/(cid+'.json'),record);children.append((p,f,record));log(f'pre-score GPU{gpu} {cid}')
  while any(p.poll() is None for p,f,r in children):time.sleep(5)
  for p,f,r in children:
   f.close();r.update(returncode=p.returncode,state='complete' if p.returncode==0 else 'failed',seconds=time.time()-r['started']);dump(BASE/'pre_score_jobs'/(r['id'].removeprefix('pre_score_')+'.json'),r)
   log(f"pre-score exit {p.returncode} {r['id']}")
  assert all(p.returncode==0 for p,f,r in children)
 finally:
  for p,f,r in children:
   if p.poll() is None:
    os.killpg(p.pid,signal.SIGTERM);p.wait()
   if not f.closed:f.close()
  os.kill(args.dispatcher,signal.SIGCONT);log('parent dispatcher resumed')
if __name__=='__main__':main()
