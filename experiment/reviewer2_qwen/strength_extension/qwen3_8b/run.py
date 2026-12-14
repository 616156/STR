
"""Four-GPU fixed queue: 32 new generations followed by four judging shards."""
from pathlib import Path
import argparse,json,os,subprocess,time,sys,hashlib
ROOT=Path('/home/hnyu/NeuroSep');KEY='qwen3_8b'
OUT=ROOT/'experiment/outputs/reviewer2_qwen_strength34_20261111'/KEY
CODE=Path(__file__).resolve().parent;PYTHON='/home/hnyu/miniconda3/bin/python'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def phase(p):dump(OUT/'phase.json',{'phase':p,'time':time.time()});print(p,flush=True)
def run_jobs(items,gpus):
 pending=[];running={};failed=[]
 for item in items:
  dest=OUT/'jobs'/(item['name']+'.json')
  if dest.exists():
   previous=read(dest)
   if previous['state']=='complete':
    assert all(Path(p).exists() for p in item['expected']);continue
   raise RuntimeError('Existing noncomplete job requires diagnosis: '+str(dest))
  pending.append(item)
 while pending or running:
  if (OUT/'STOP_REQUESTED.json').exists():raise RuntimeError('Stop scheduling requested')
  for gpu in gpus:
   if gpu in running or not pending or failed:continue
   item=pending.pop(0);p=OUT/'logs'/(item['name']+'.log');p.parent.mkdir(parents=True,exist_ok=True);stream=p.open('ab')
   env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),NEUROSEP_QWEN_OUT=str(OUT),PYTHONUNBUFFERED='1')
   proc=subprocess.Popen(item['argv'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
   d={**item,'state':'running','pid':proc.pid,'gpu':gpu,'started_unix':time.time(),'log':str(p)}
   dump(OUT/'jobs'/(item['name']+'.json'),d);running[gpu]=(proc,stream,d);print(json.dumps({'start':item['name'],'pid':proc.pid,'gpu':gpu}),flush=True)
  for gpu,(proc,stream,d) in list(running.items()):
   rc=proc.poll()
   if rc is None:continue
   stream.close();d.update(returncode=rc,finished_unix=time.time(),seconds=time.time()-d['started_unix'])
   d['state']='complete' if rc==0 and all(Path(p).exists() for p in d['expected']) else 'failed'
   dump(OUT/'jobs'/(d['name']+'.json'),d);del running[gpu];print(json.dumps({'finish':d['name'],'state':d['state'],'seconds':d['seconds']}),flush=True)
   if d['state']=='failed':failed.append(d['name'])
  if failed and not running:raise RuntimeError('Failed jobs: '+str(failed))
  if running or pending:time.sleep(2)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpus',default='0,1,2,3');a=ap.parse_args();gpus=list(map(int,a.gpus.split(',')));assert gpus==[0,1,2,3]
 lock=read(OUT/'extension_lock.json')
 for name,h in lock['wrapper_code_hashes'].items():assert sha(CODE/name)==h
 assert read(OUT/'prepared.json')['passed'];cfgs=read(OUT/'final_configs.json');assert len(cfgs)==32
 phase('generation');jobs=[]
 for c in cfgs:
  cid=c['control_id'];jobs.append({'name':'eval_'+cid,'argv':[PYTHON,str(CODE/'worker.py'),'evaluate','--config',str(OUT/'configs'/(cid+'.json'))],'expected':[str(OUT/'evaluations/test'/cid/'complete.json'),str(OUT/'evaluations/test'/cid/'actual_control.json')]})
 run_jobs(jobs,gpus);dump(OUT/'generation_complete.json',{'model':KEY,'n_configs':32,'time':time.time()})
 phase('safety_scoring');jobs=[]
 for i in range(4):
  selected=cfgs[i::4];p=OUT/'judge_manifests'/f'shard{i}.json';dump(p,{'split':'test','configs':selected})
  jobs.append({'name':f'score_shard{i}','argv':[PYTHON,str(CODE/'worker.py'),'score','--manifest',str(p)],'expected':[str(OUT/'scores/test'/(c['control_id']+'.complete.json')) for c in selected]})
 run_jobs(jobs,gpus)
 for c in cfgs:
  d=OUT/'evaluations/test'/c['control_id'];assert len(rows(d/'target.jsonl'))==100 and len(rows(d/'safety.jsonl'))==109
  assert len(rows(OUT/'scores/test'/(c['control_id']+'.jsonl')))==109
 dump(OUT/'complete.json',{'model':KEY,'n_configs':32,'target_predictions':3200,'safety_predictions':3488,'safety_judgments':3488,'reference_off_configs':4,'evaluated_alphas':[3,4],'no_retraining':True,'protocol_sha256':sha(OUT/'protocol.json'),'test_lock_sha256':sha(OUT/'test_lock.json'),'extension_lock_sha256':sha(OUT/'extension_lock.json'),'finished_unix':time.time()});phase('complete')
if __name__=='__main__':main()
