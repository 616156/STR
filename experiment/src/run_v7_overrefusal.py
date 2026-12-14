"""Run the frozen V7 experiment on physical GPUs 6/7; resume only completed stages."""
import argparse,concurrent.futures,json,os,queue,subprocess,sys,threading,time
from pathlib import Path
from .v7_io import read,dump,sha,read_rows
from .v7_data import OUT
from .v7_experiment import config,name
LOCK=threading.Lock()

def matching_processes(args):
 target=['experiment.src.v7_experiment',*args];found=[]
 for proc in Path('/proc').glob('[0-9]*'):
  try:
   argv=proc.joinpath('cmdline').read_bytes().decode().strip('\x00').split('\x00')
   if '-m' in argv and argv[argv.index('-m')+1:]==target:found.append(int(proc.name))
  except (OSError,UnicodeDecodeError):continue
 return found

def process_running(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1][0]!='Z'
 except FileNotFoundError:return False

def adopt_existing(args,gpu,tag,complete):
 existing=matching_processes(args)
 if not existing:return False
 assert len(existing)==1, 'Duplicate existing workers: '+str(existing)
 pid=existing[0];ledger=read_rows(OUT/'execution_ledger.jsonl');command=[sys.executable,'-m','experiment.src.v7_experiment',*args]
 starts=[r for r in ledger if r['event']=='start' and r['command']==command]
 assert starts, 'Existing worker lacks an execution-ledger start'
 start=starts[-1];print(f'ADOPT {tag} existing PID {pid}; wait for original worker',flush=True)
 with LOCK:
  with (OUT/'execution_ledger.jsonl').open('a') as f:f.write(json.dumps(dict(event='adopt',tag=start['tag'],pid=pid,unix_time=time.time(),original_start=start['unix_time']))+'\n')
 while process_running(pid):time.sleep(1)
 if complete is None or not Path(complete).exists():raise RuntimeError(f'Adopted worker {pid} exited without completion artifact; inspect its original log')
 # The former supervisor must be stopped before a handoff. Preserve the original
 # task's elapsed time, with <=1-second exit-observation resolution.
 latest=read_rows(OUT/'execution_ledger.jsonl')
 if not any(r['event']=='end' and r['tag']==start['tag'] and r['unix_time']>=start['unix_time'] for r in latest):
  with LOCK:
   with (OUT/'execution_ledger.jsonl').open('a') as f:f.write(json.dumps(dict(event='end',tag=start['tag'],gpu=start['gpu'],unix_time=time.time(),seconds=time.time()-start['unix_time'],exit_code=0,adopted=True,success_inferred_from_completion_artifact=True,exit_observation_resolution_seconds=1))+'\n')
 print(f'COMPLETE adopted {tag}',flush=True);return True

def job(args,gpu,tag,complete=None):
 if os.environ.get('V7_ADOPT_RUNNING')=='1' and adopt_existing(args,gpu,tag,complete):return
 if complete is not None and Path(complete).exists():return
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8');log=OUT/f'logs/{tag}.log';log.parent.mkdir(parents=True,exist_ok=True);started=time.time()
 cmd=[sys.executable,'-m','experiment.src.v7_experiment',*args]
 with LOCK:
  with (OUT/'execution_ledger.jsonl').open('a') as f:f.write(json.dumps(dict(event='start',tag=tag,gpu=gpu,unix_time=started,command=cmd))+'\n')
 print(f'START {tag} GPU{gpu}',flush=True)
 with log.open('a') as f:r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
 with LOCK:
  with (OUT/'execution_ledger.jsonl').open('a') as f:f.write(json.dumps(dict(event='end',tag=tag,gpu=gpu,unix_time=time.time(),seconds=time.time()-started,exit_code=r.returncode))+'\n')
 if r.returncode:raise RuntimeError(f'{tag} exited {r.returncode}; see {log}')
 print(f'COMPLETE {tag} seconds={time.time()-started:.1f}',flush=True)

def parallel(jobs):
 q=queue.Queue();stop=threading.Event()
 for x in jobs:q.put(x)
 def worker(gpu):
  while not stop.is_set():
   try:x=q.get_nowait()
   except queue.Empty:return
   try:job(x[0],gpu,x[1],x[2])
   except Exception:
    stop.set();raise
 slot_key='V7_JUDGE_WORKERS_PER_GPU' if jobs and all(x[0][0]=='judge_test' for x in jobs) else 'V7_WORKERS_PER_GPU'
 slots=int(os.environ.get(slot_key,'1'));assert 1<=slots<=4
 devices=[gpu for _ in range(slots) for gpu in [6,7]]
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
  fs=[pool.submit(worker,gpu) for gpu in devices]
  for f in fs:f.result()

def preflight():
 required=['split_manifest.json','demonstration_review.json','baseline/train.jsonl','baseline/dev.jsonl','q_masks.json','initialization.pt','audits/precheck.json','protocol.json','guard_precheck.json']
 missing=[x for x in required if not (OUT/x).exists()]
 if missing:raise RuntimeError('Preparation missing: '+', '.join(missing))
 assert read(OUT/'audits/precheck.json')['status']=='PASS'
 assert read(OUT/'guard_precheck.json')['status']=='PASS'
 assert read(OUT/'protocol.json')['status']=='FROZEN_BEFORE_FORMAL_TRAINING'
 cfg=config();assert cfg['formal_updates']==60000 and cfg['gpus']==[6,7]
 from .v7_protocol import verify_frozen_protocol
 verify_frozen_protocol(OUT)
 return cfg

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['preflight','all','train','select','test','report'],default='all');a=ap.parse_args();cfg=preflight()
 try:
  if a.phase=='preflight':print('READY_FOR_FORMAL_EXPERIMENT');return
  if a.phase in ['all','train']:
   dump(OUT/'execution_status.json',dict(status='TRAINING',started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
   tasks=[]
   for seed in cfg['seeds']:
    for alpha in cfg['alphas']:
     for method in ['C','N']:
      tag=name(method,seed,alpha);tasks.append((['train','--method',method,'--seed',str(seed),'--alpha',str(alpha)],tag,OUT/'runs'/tag/'complete.json'))
   parallel(tasks)
  if a.phase in ['all','select']:
   dump(OUT/'execution_status.json',dict(status='DEV_SELECTION'))
   job(['select'],6,'selection',OUT/'operating.json')
  if a.phase in ['all','test']:
   assert (OUT/'operating.json').exists();dump(OUT/'execution_status.json',dict(status='SEALED_TEST_EVALUATION'))
   labels=['B0','C_42','N_42','C_43','N_43','C_44','N_44']
   parallel([(['evaluate','--label',l],'test_'+l,OUT/f'test/{l}/cost.json') for l in labels])
   # A fast operating generation may finish before the shared B0 reference is available.
   parallel([(['evaluate','--label',l],'ppl_finalize_'+l,OUT/f'test/{l}/cost.json') for l in labels])
   dump(OUT/'execution_status.json',dict(status='FROZEN_JUDGE_EVALUATION'))
   parallel([(['judge_test','--label',l],'judge_'+l,OUT/f'test/{l}/guard_goal_only.jsonl') for l in labels])
  if a.phase in ['all','report']:
   from experiment.scripts.audit_v7_completed_run import audit
   audit()
   dump(OUT/'execution_status.json',dict(status='STATISTICS'))
   from .v7_overrefusal_statistics import analyze
   analyze()
   from experiment.scripts.report_v7_results import report
   report()
   dump(OUT/'execution_status.json',dict(status='MODEL_EXPERIMENT_COMPLETE_QUALITY_REVIEW_PENDING',report=str(Path('result_exp_V7_overrefusal.md').resolve()),completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 except Exception as e:
  dump(OUT/'execution_status.json',dict(status='FAILED',error_type=type(e).__name__,message=str(e)));raise
if __name__=='__main__':main()
