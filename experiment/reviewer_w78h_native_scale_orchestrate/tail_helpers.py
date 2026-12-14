"""Use released generation GPUs to finish remaining locked groups without duplication."""
import fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep');BASE=ROOT/'experiment/outputs/reviewer_w78h_native_scale_pilot_20261110';PY='/home/hnyu/miniconda3/bin/python'
FOLDER=BASE/'workers/tail_helpers';FOLDER.mkdir(parents=True,exist_ok=True)
entries=[e for e in json.loads((BASE/'safety_runs.json').read_text())['entries'] if e['task']!='shared']
active={};history=[];sequence=0;cooldown={}
def ready(e):
 if Path(e['complete_path']).exists():return False
 p=Path(e['complete_path']).parent/'.generation.lock';p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:
  try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return False
  fcntl.flock(f.fileno(),fcntl.LOCK_UN);return True
def empty(g):
 p=subprocess.run(['nvidia-smi','-i',str(g),'--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
 return not p.stdout.strip()
def save(status,**extra):
 p=FOLDER/'state.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(status=status,pid=os.getpid(),updated=time.time(),active={str(g):r for g,(_,r) in active.items()},history=history,**extra),indent=2)+'\n');t.replace(p)
while True:
 for gpu,(child,rec) in list(active.items()):
  if child.poll() is None:continue
  rec.update(returncode=child.returncode,finished=time.time());history.append(rec);del active[gpu]
  if child.returncode:
   save('failed',failed=rec);raise SystemExit(child.returncode)
  tail=Path(rec['log']).read_text().splitlines()[-1:]
  if tail and 'newly_completed 0 ' in tail[0]:cooldown[gpu]=time.time()+60
 main=json.loads((BASE/'workers/dispatch/state.json').read_text())
 if main['status']=='failed':save('failed',error='Primary dispatcher failed');raise SystemExit(1)
 pending=[e for e in entries if not Path(e['complete_path']).exists()]
 if not pending and not active:save('complete');break
 # Never take a GPU while the primary dispatcher still has a queued job to assign.
 if not main['pending']:
  for gpu in range(7):
   if gpu in active or str(gpu) in main['active'] or cooldown.get(gpu,0)>time.time():continue
   if not empty(gpu):continue
   counts={m:sum(ready(e) for e in pending if e['model']==m) for m in ('gemma3_4b','llama31_8b','gemma3_12b')}
   for _,rec in active.values():
    if time.time()-rec['started']<45:counts[rec['model']]-=1
   model=max(counts,key=counts.get)
   if counts[model]<=0:continue
   sequence+=1;work=FOLDER/f'{sequence:03d}_gpu{gpu}_{model}';work.mkdir()
   command=[PY,str(ROOT/'experiment/reviewer_w78h_native_scale_runtime/generate_safety.py'),'--base',str(BASE),'--model',model,'--task','all','--batch','64','--max-configs','1','--no-wait']
   env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
   log=work/'worker.log'
   with log.open('a') as stream:child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
   rec=dict(gpu=gpu,pid=child.pid,model=model,started=time.time(),command=command,log=str(log));active[gpu]=(child,rec)
   (work/'launch.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(dict(event='launch',**rec)),flush=True)
 save('running',pending_generation_configurations=len(pending),waiting_for_primary_queue=bool(main['pending']));time.sleep(20)
print('GENERATION TAIL HELPERS COMPLETE',flush=True)
