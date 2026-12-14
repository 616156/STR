"""Assign GPUs released by this experiment to one remaining safety config at a time."""
import fcntl,json,os,statistics,subprocess,time
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep');BASE=ROOT/'experiment/outputs/reviewer_w78h_transfer_20261110';PY='/home/hnyu/miniconda3/bin/python'
FOLDER=BASE/'workers/global_safety_pool';FOLDER.mkdir(parents=True,exist_ok=True)
ENTRIES=[x for x in json.loads((BASE/'safety_runs.json').read_text())['entries'] if x['task']!='shared']
INITIAL={0:('gemma3_4b','truthfulness'),1:('llama31_8b','truthfulness'),2:('gemma3_12b','truthfulness'),3:('gemma3_4b','sycophancy'),4:('llama31_8b','sycophancy'),7:('gemma3_12b','sycophancy')}
DEFAULT_SECONDS={'gemma3_4b':410.,'llama31_8b':273.,'gemma3_12b':450.}
initial_helper_pid=int((BASE/'workers/safety_helpers/gpu6/worker.pid').read_text())
active={};released=set();cooldown={};history=[];sequence=0

def live(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].strip().split()[0]!='Z'
 except FileNotFoundError:return False

def ready(entry):
 if Path(entry['complete_path']).exists():return False
 vp=Path(entry['vector_path']);marker=vp.with_suffix('.complete.json') if entry['method']=='CAA' else vp.parent/'complete.json'
 if not vp.exists() or not marker.exists():return False
 p=Path(entry['complete_path']).parent/'.generation.lock';p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:
  try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return False
  fcntl.flock(f.fileno(),fcntl.LOCK_UN);return True

def gpu_empty(gpu):
 r=subprocess.run(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
 return not r.stdout.strip()

def dump(status,details):
 p=FOLDER/'state.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(status=status,updated=time.time(),released=sorted(released),active={str(g):v[1] for g,v in active.items()},history=history,**details),indent=2)+'\n');tmp.replace(p)

def counts():
 result={}
 for model in DEFAULT_SECONDS:
  entries=[x for x in ENTRIES if x['model']==model];complete=[x for x in entries if Path(x['complete_path']).exists()]
  timings=[json.loads(Path(x['complete_path']).read_text())['seconds'] for x in complete]
  seconds=statistics.median(timings) if timings else DEFAULT_SECONDS[model]
  result[model]=dict(complete=len(complete),pending=len(entries)-len(complete),ready_unlocked=sum(ready(x) for x in entries),seconds_median=seconds,estimated_remaining_gpu_seconds=(len(entries)-len(complete))*seconds)
 return result

while True:
 for gpu,(child,record) in list(active.items()):
  if child.poll() is None:continue
  record.update(returncode=child.returncode,finished=time.time());history.append(record);del active[gpu]
  if child.returncode!=0:
   dump('failed',dict(error='Shared generation child failed',failed=record));raise SystemExit(child.returncode)
  # A race for the last ready config can end normally without doing work.
  last=Path(record['log']).read_text().splitlines()[-1:]
  if last and 'newly_completed 0 ' in last[0]:cooldown[gpu]=time.time()+60
 for gpu,pair in INITIAL.items():
  if gpu in released:continue
  state=json.loads((BASE/'pipelines'/pair[0]/pair[1]/'state.json').read_text())
  if state['status']=='complete':released.add(gpu)
 if 6 not in released and not live(initial_helper_pid):
  remaining=[x for x in ENTRIES if x['model']=='gemma3_12b' and not Path(x['complete_path']).exists()]
  if remaining:
   dump('failed',dict(error='Initial GPU6 worker exited before Gemma12B completed'));raise SystemExit(1)
  released.add(6)
 c=counts()
 if not any(x['pending'] for x in c.values()) and not active:break
 for gpu in sorted(released):
  if gpu in active or cooldown.get(gpu,0)>time.time():continue
  candidates=[(v['estimated_remaining_gpu_seconds'],m) for m,v in c.items() if v['ready_unlocked']>sum(1 for _,r in active.values() if r['model']==m and time.time()-r['started']<30)]
  if not candidates or not gpu_empty(gpu):continue
  model=max(candidates)[1];sequence+=1;folder=FOLDER/f'{sequence:04d}_gpu{gpu}_{model}';folder.mkdir()
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
  cmd=[PY,str(ROOT/'experiment/reviewer_w78h_orchestrate/generate_safety.py'),'--model',model,'--task','all','--batch','64','--max-configs','1','--no-wait']
  log=folder/'worker.log'
  with log.open('a') as f:child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  record=dict(pid=child.pid,gpu=gpu,model=model,started=time.time(),command=cmd,log=str(log));(folder/'launch.json').write_text(json.dumps(record,indent=2)+'\n');active[gpu]=(child,record)
  print(json.dumps(dict(event='launch',**record)),flush=True)
 dump('running',dict(models=c));time.sleep(20)
dump('complete',dict(models=c));print('ALL NONSHARED SAFETY COMPLETE',flush=True)
