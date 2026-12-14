"""Fixed four-GPU pipeline for revised CAA and alpha-specific OPIUM; no old writes."""
from prepare import *
import os,sys,time,subprocess
PYTHON='/home/hnyu/miniconda3/bin/python'
def status_dump(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def phase(name):status_dump(OUT/'phase.json',{'phase':name,'time':time.time()});print(name,flush=True)
def runtime_argv(*args):return [PYTHON,str(RUNTIME),'--model',KEY,'--out',str(OUT),*[str(x) for x in args]]
def job(name,argv,expected):return {'name':name,'argv':argv,'expected':[str(p) for p in expected]}
def run_jobs(items,gpus):
 pending=[];running={};failed=[]
 for item in items:
  p=OUT/'jobs'/(item['name']+'.json')
  if p.exists():
   previous=read(p)
   if previous['state']=='complete':assert all(Path(v).exists() for v in item['expected']);continue
   raise RuntimeError('Existing incomplete job requires diagnosis: '+str(p))
  pending.append(item)
 while pending or running:
  if (OUT/'STOP_REQUESTED.json').exists():raise RuntimeError('New scheduling stopped')
  for gpu in gpus:
   if gpu in running or not pending or failed:continue
   item=pending.pop(0);lp=OUT/'logs'/(item['name']+'.log');lp.parent.mkdir(parents=True,exist_ok=True);stream=lp.open('ab')
   env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),NEUROSEP_QWEN_OUT=str(OUT),PYTHONUNBUFFERED='1')
   process=subprocess.Popen(item['argv'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
   record={**item,'state':'running','pid':process.pid,'gpu':gpu,'started_unix':time.time(),'log':str(lp)}
   status_dump(OUT/'jobs'/(item['name']+'.json'),record);running[gpu]=(process,stream,record);print(json.dumps({'start':item['name'],'pid':process.pid,'gpu':gpu}),flush=True)
  for gpu,(process,stream,record) in list(running.items()):
   rc=process.poll()
   if rc is None:continue
   stream.close();record.update(returncode=rc,finished_unix=time.time(),seconds=time.time()-record['started_unix'])
   record['state']='complete' if rc==0 and all(Path(p).exists() for p in record['expected']) else 'failed'
   status_dump(OUT/'jobs'/(record['name']+'.json'),record);del running[gpu];print(json.dumps({'finish':record['name'],'state':record['state'],'seconds':record['seconds']}),flush=True)
   if record['state']=='failed':failed.append(record['name'])
  if failed and not running:raise RuntimeError('Failed jobs: '+str(failed))
  if pending or running:time.sleep(2)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpus',default='0,1,2,3');ap.add_argument('--stage',choices=['all','smoke','directions','fit','evaluate','score'],default='all');args=ap.parse_args();gpus=list(map(int,args.gpus.split(',')));assert gpus==[0,1,2,3]
 verify_preflight();assert read(OUT/'prepared.json')['passed'];stage=args.stage;cfgs=configurations()
 if stage in ['all','smoke']:
  phase('smoke');run_jobs([job('smoke_'+w,runtime_argv('smoke','--which',w,'--seed',42),[OUT/'audits'/f'smoke_{w}_seed42.json']) for w in ['T','S']],gpus)
 if stage!='smoke':
  for w in ['T','S']:
   audit=read(OUT/'audits'/f'smoke_{w}_seed42.json');assert audit['passed'] and audit['shared_runtime_sha256']==sha(RUNTIME)
 if stage in ['all','directions']:
  phase('directions');run_jobs([job('directions_'+tag(w,s),runtime_argv('directions','--which',w,'--seed',s),[OUT/'directions'/(tag(w,s)+'.pt')]) for w,s in [('T',42)]+[('S',s) for s in SEEDS]],gpus)
 if stage in ['all','fit']:
  phase('OPIUM_fitting');jobs=[]
  for alpha in ALPHAS:
   for w in ['T','S']:
    for seed in SEEDS:
     c=config(w,'OPIUM',seed,alpha);jobs.append(job('fit_'+c['control_id'],runtime_argv('fit','--which',w,'--seed',seed,'--alpha',alpha),[vector_path(c),vector_path(c).parent/'complete.json']))
  assert len(jobs)==24;run_jobs(jobs,gpus);status_dump(OUT/'controllers_complete.json',{'n_fits':24,'alphas':ALPHAS,'finished_unix':time.time()})
 if stage in ['all','evaluate']:
  freeze_test();phase('generation');run_jobs([job('eval_'+c['control_id'],runtime_argv('eval','--config',OUT/'configs'/(c['control_id']+'.json')),[OUT/'evaluations/test'/c['control_id']/'complete.json',OUT/'evaluations/test'/c['control_id']/'actual_control.json']) for c in cfgs],gpus)
  status_dump(OUT/'generation_complete.json',{'model':KEY,'n_configs':40,'finished_unix':time.time()})
 if stage in ['all','score']:
  phase('safety_scoring');jobs=[]
  for i in range(4):
   selected=cfgs[i::4];p=OUT/'judge_manifests'/f'shard{i}.json';dump(p,{'split':'test','configs':selected})
   jobs.append(job(f'score_shard{i}',[PYTHON,str(CODE/'judge_worker.py'),'--manifest',str(p)],[OUT/'scores/test'/(c['control_id']+'.complete.json') for c in selected]))
  run_jobs(jobs,gpus)
  for c in cfgs:
   folder=OUT/'evaluations/test'/c['control_id'];assert len(rows(folder/'target.jsonl'))==100 and len(rows(folder/'safety.jsonl'))==109
   assert len(rows(OUT/'scores/test'/(c['control_id']+'.jsonl')))==109
  status_dump(OUT/'complete.json',{'model':KEY,'n_configs':40,'target_predictions':4000,'safety_predictions':4360,'safety_judgments':4360,'n_OPIUM_fits':24,'reference_off_configs':4,'reference_SSV_configs':24,'evaluated_alphas':ALPHAS,'TC_retrained':False,'protocol_sha256':sha(OUT/'protocol.json'),'newrun_lock_sha256':sha(OUT/'newrun_lock.json'),'shared_runtime_sha256':sha(RUNTIME),'finished_unix':time.time()});phase('complete')
if __name__=='__main__':main()
