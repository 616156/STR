"""Four-GPU fixed pipeline for revised CAA and per-alpha OPIUM only."""
from pathlib import Path
import os,sys,json,time,subprocess,argparse
from prepare import ROOT,KEY,OUT,SOURCE,CODE,RUNTIME,SHARED,read,sha,dump,configs,direction_path,vector_path,verify_pipeline
PYTHON='/home/hnyu/miniconda3/bin/python';GPUS=[4,5,6,7]
def phase(name):dump(OUT/'phase.json',{'phase':name,'time':time.time()},False);print(name,flush=True)
def job(name,args,expected):return {'name':name,'argv':[PYTHON,str(RUNTIME),'--model',KEY,'--out',str(OUT),*map(str,args)],'expected':list(map(str,expected))}
def run_jobs(jobs):
 pending=[];running={};failed=[]
 for item in jobs:
  p=OUT/'jobs'/(item['name']+'.json')
  if p.exists() and read(p).get('state')=='complete':assert all(Path(x).exists() for x in item['expected']);continue
  if p.exists() and read(p).get('state') in ['failed','running']:raise RuntimeError('Review prior job state before restarting: '+item['name'])
  pending.append(item)
 while pending or running:
  if (OUT/'STOP_REQUESTED.json').exists():raise RuntimeError('Scheduling stopped; existing children remain auditable')
  for gpu in GPUS:
   if gpu in running or not pending or failed:continue
   item=pending.pop(0);log=OUT/'logs'/(item['name']+'.log');log.parent.mkdir(parents=True,exist_ok=True);stream=log.open('ab');env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),NEUROSEP_QWEN_OUT=str(OUT),PYTHONUNBUFFERED='1')
   process=subprocess.Popen(item['argv'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT);record={**item,'state':'running','pid':process.pid,'gpu':gpu,'started_unix':time.time(),'log':str(log),'shared_protocol_sha256':sha(SHARED)};dump(OUT/'jobs'/(item['name']+'.json'),record,False);running[gpu]=(process,stream,record);print(json.dumps({'started':item['name'],'gpu':gpu,'pid':process.pid}),flush=True)
  for gpu,(process,stream,record) in list(running.items()):
   rc=process.poll()
   if rc is None:continue
   stream.close();record.update(returncode=rc,seconds=time.time()-record['started_unix'],finished_unix=time.time());record['state']='complete' if rc==0 and all(Path(p).exists() for p in record['expected']) else 'failed';dump(OUT/'jobs'/(record['name']+'.json'),record,False);del running[gpu];print(json.dumps({'finished':record['name'],'state':record['state']}),flush=True)
   if record['state']=='failed':failed.append(record['name'])
  if failed and not running:raise RuntimeError('Jobs failed: '+', '.join(failed))
  if pending or running:time.sleep(2)
def freeze_test(cc):
 lock=verify_pipeline();old=read(SOURCE/'test_lock.json')
 for c in cc:
  assert direction_path(c).exists()
  if c['method']=='OPIUM':assert vector_path(c).exists() and vector_path(c).with_name('complete.json').exists()
 final={**lock,'basis_sha256':sha(OUT/'basis.json'),'data_manifest_sha256':sha(OUT/'data/manifest.json'),'tc_hashes':{c['control_id']:None if c['which']=='T' else old['tc_hashes'][f"S_seed{c['seed']}_off"] for c in cc},'direction_hashes':{c['control_id']:sha(direction_path(c)) for c in cc},'vector_hashes':{c['control_id']:sha(vector_path(c)) for c in cc if c['method']=='OPIUM'},'created_before_test':True,'no_test_dependent_model_or_strength_selection':True}
 dump(OUT/'newrun_lock.json',final)
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','directions','fit','freeze','evaluate','score'],default='all');a=p.parse_args();verify_pipeline()
 for w in ['T','S']:
  smoke=read(OUT/'audits'/f'smoke_{w}_seed42.json');assert smoke['passed'] and smoke['shared_runtime_sha256']==sha(RUNTIME)
 cc=configs();assert read(OUT/'final_configs.json')==cc
 if a.stage in ['all','directions']:
  phase('directions');run_jobs([job(f'directions_{w}_{s}',['directions','--which',w,'--seed',s],[OUT/'directions'/('T.pt' if w=='T' else f'S_seed{s}.pt')]) for w,s in [('T',42),('S',42),('S',43),('S',44)]])
 if a.stage in ['all','fit']:
  phase('OPIUM_fitting');run_jobs([job('fit_'+c['control_id'],['fit','--which',c['which'],'--seed',c['seed'],'--alpha',c['alpha']],[vector_path(c),vector_path(c).with_name('complete.json')]) for c in cc if c['method']=='OPIUM'])
 if a.stage in ['all','freeze','evaluate']:freeze_test(cc)
 if a.stage in ['all','evaluate']:
  phase('test');run_jobs([job('eval_'+c['control_id'],['eval','--config',OUT/'configs'/(c['control_id']+'.json')],[OUT/'evaluations/test'/c['control_id']/'complete.json']) for c in cc]);dump(OUT/'generation_complete.json',{'model':KEY,'n_configs':40,'protocol_sha256':sha(OUT/'protocol.json'),'time':time.time()})
 if a.stage in ['all','score']:
  phase('scoring');jobs=[]
  for shard in range(4):
   selected=cc[shard::4];path=OUT/'score_manifests'/f'test_{shard}.json';dump(path,{'configs':selected,'split':'test'});jobs.append({'name':f'score_test_{shard}','argv':[PYTHON,str(CODE/'judge.py'),'--manifest',str(path)],'expected':[str(OUT/'scores/test'/(c['control_id']+'.complete.json')) for c in selected]})
  run_jobs(jobs)
  for c in cc:
   cid=c['control_id'];assert read(OUT/'scores/test'/(cid+'.complete.json'))['n']==109;meta=read(OUT/'evaluations/test'/cid/'complete.json');assert meta['target_n']==100 and meta['safety_n']==109
  dump(OUT/'complete.json',{'model':KEY,'n_configs':40,'alphas':[1,2,3,4],'new_target_rows':4000,'new_safety_rows':4360,'new_safety_judgments':4360,'OPIUM_fits':24,'reused_reference_configs':28,'all_planned_stages_complete':True,'protocol_sha256':sha(OUT/'protocol.json'),'newrun_lock_sha256':sha(OUT/'newrun_lock.json'),'time':time.time()});phase('complete')
if __name__=='__main__':main()
