"""Resume-safe scheduler for the fixed three-model alpha=2 extension."""
from prepare import *
import os,subprocess,time,sys,signal
PYTHON='/home/hnyu/miniconda3/bin/python'
def log(x):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),x,flush=True)
def available():
 # UUID maps avoid physical/logical CUDA numbering ambiguity.
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 used={x.split(',')[0].strip() for x in apps.splitlines() if x.strip()}
 return [int(parts[0]) for line in gpu.splitlines() if (parts:=[x.strip() for x in line.split(',')]) and int(parts[0]) in range(8) and parts[1] not in used and int(parts[2])<1024]
def verify_model(m):
 out=Path(m['out']);lock=read(out/'test_lock.json')
 for name,h in lock['code_hashes'].items():assert sha(Path(m['code'])/name)==h
 assert sha(out/'protocol.json')==lock['protocol_sha256']
 assert sha(out/'data/manifest.json')==lock['data_manifest_sha256']
 for f,h in read(out/'data/manifest.json')['files'].items():assert sha(out/'data'/f)==h
 if (out/'legacy_library_hashes.json').exists():
  for f,h in read(out/'legacy_library_hashes.json').items():assert sha(f)==h
 return lock

def run_jobs(jobs,models,stage):
 todo=[];active={};(BASE/'jobs').mkdir(exist_ok=True);(BASE/'logs').mkdir(exist_ok=True)
 for j in jobs:
  old=BASE/'jobs'/(j['id']+'.json')
  if old.exists() and read(old).get('returncode')==0:
   assert read(old)['argv']==j['argv'];continue
  todo.append(j)
 lastlog=0
 try:
  while todo or active:
   if (BASE/'STOP_REQUESTED.json').exists():raise RuntimeError('User requested stop')
   for gpu in available():
    if gpu in active or not todo:continue
    j=todo.pop(0);m=models[j['model']];verify_model(m);env=os.environ.copy();env.update(m['env']);env['CUDA_VISIBLE_DEVICES']=str(gpu)
    f=(BASE/'logs'/(j['id']+'.log')).open('a');p=subprocess.Popen(j['argv'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    record={**j,'pid':p.pid,'gpu':gpu,'state':'running','started':time.time(),'protocol_sha256':sha(Path(m['out'])/'protocol.json')};dump(BASE/'jobs'/(j['id']+'.json'),record);active[gpu]=(p,f,record);log(f"GPU{gpu} start {j['id']}")
   for gpu,(p,f,r) in list(active.items()):
    rc=p.poll()
    if rc is None:continue
    f.close();r.update(returncode=rc,state='complete' if rc==0 else 'failed',seconds=time.time()-r['started']);dump(BASE/'jobs'/(r['id']+'.json'),r);del active[gpu];log(f"GPU{gpu} exit {rc} {r['id']}")
    if rc:raise RuntimeError('Job failed: '+r['id'])
   status={'stage':stage,'pending':len(todo),'active':{str(g):{'id':r['id'],'model':r['model'],'pid':p.pid} for g,(p,f,r) in active.items()},'time':time.time()};dump(BASE/'queue_status.json',status)
   if time.time()-lastlog>60:log(f'{stage}: pending {len(todo)}, active {len(active)}');lastlog=time.time()
   if todo or active:time.sleep(5)
 except BaseException:
  for p,f,r in active.values():
   if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   f.close()
  raise

def main():
 models=read(BASE/'models.json');jobs=[]
 for key,m in models.items():
  lock=verify_model(m);out=Path(m['out']);plan=read(out/'evaluation_plan.json');dev={r['config']['control_id']:r for r in read(Path(m['source'])/'dev_curves.json')}
  for cid in plan['new_test_configs']:
   seconds={'gemma3_12b':5100,'gemma3_4b':2500,'llama31_8b':1300}[key]
   seconds*=max(.7,min(2.,dev[cid]['mean_new_tokens']/({'gemma3_12b':1100,'gemma3_4b':1150,'llama31_8b':130}[key])))
   jobs.append({'id':f'eval_{key}_{cid}','model':key,'control_id':cid,'estimate':seconds,'argv':[PYTHON,str(Path(m['code'])/'evaluate.py'),'--config',str(out/'configs'/(cid+'.json')),'--split','test']})
 jobs.sort(key=lambda j:-j['estimate']);dump(BASE/'generation_jobs.json',jobs);run_jobs(jobs,models,'generation')
 scorejobs=[]
 for key,m in models.items():
  out=Path(m['out']);plan=read(out/'evaluation_plan.json');cfgs=[read(out/'configs'/(cid+'.json')) for cid in plan['new_test_configs']]
  for shard in range(min(8,len(cfgs))):
   manifest=out/'score_manifests'/f'high_test_{shard}.json';dump(manifest,{'configs':cfgs[shard::8],'split':'test'})
   scorejobs.append({'id':f'score_{key}_{shard}','model':key,'argv':[PYTHON,str(Path(m['code'])/'score.py'),'--manifest',str(manifest)]})
 run_jobs(scorejobs,models,'scoring')
 dump(BASE/'queue_status.json',{'stage':'reporting','pending':0,'active':{},'time':time.time()})
 subprocess.run([PYTHON,str(Path(__file__).parent/'report.py')],check=True)
 dump(BASE/'complete.json',{'models':list(models),'alpha':2,'new_test_configs':len(jobs),'all_stages_complete':True,'time':time.time()});log('COMPLETE')
if __name__=='__main__':main()
