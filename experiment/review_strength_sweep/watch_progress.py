"""Read-only live worker supervision, plus a periodic CPU-only target snapshot."""
from prepare import *
from judge_revision import score_directory
import os,time,subprocess,collections
reused={(r['model'],r['split'],r['control_id']) for r in read(BASE/'reuse_manifest.json')}
last_snapshot=0;last_state=None;last_emit=0
while True:
 now=time.time();queue=read(BASE/'queue_status.json') if (BASE/'queue_status.json').exists() else {};active=queue.get('active',{});by_model={}
 for model in ['gemma3_4b','llama31_8b','gemma3_12b']:
  out=BASE/model;by_model[model]={split:dict(target_verified=len({p.parent.name for p in (out/'evaluations'/split).glob('*/target_complete.json')} | {cid for m,sp,cid in reused if m==model and sp==split}),generated=len(list((out/'evaluations'/split).glob('*/complete.json'))),scored=len(list((score_directory(model)/split).glob('*.complete.json')))) for split in ['dev','test']}
 workers=[]
 for gpu,r in active.items():
  log=BASE/'logs'/(r['id']+'.log');workers.append(dict(gpu=int(gpu),id=r['id'],pid=r['pid'],alive=(Path('/proc')/str(r['pid'])).exists(),log_age_seconds=round(now-log.stat().st_mtime,1) if log.exists() else None))
 attention=read(BASE/'attention_needed.json') if (BASE/'attention_needed.json').exists() else None;failure_files=[str(path) for path in BASE.glob('*/failures/*.json')]+[str(path) for path in (BASE/'quarantined_jobs').glob('*.json')]
 state=dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=queue.get('stage'),pending=queue.get('pending'),by_model=by_model,workers=workers,early_score=read(BASE/'early_score_status.json') if (BASE/'early_score_status.json').exists() else None,attention=attention,failure_files=failure_files)
 dump(BASE/'live_progress.json',state)
 identity=json.dumps(dict(stage=state['stage'],pending=state['pending'],by_model=by_model,early_score_status=(state['early_score'] or {}).get('status')),sort_keys=True)
 if identity!=last_state or now-last_emit>=300:
  print(json.dumps(state,ensure_ascii=False),flush=True);last_state=identity;last_emit=now
 if attention or failure_files or any(not w['alive'] or (w['log_age_seconds'] or 0)>900 for w in workers):
  print('MONITOR_REQUIRES_INSPECTION',flush=True)
 if queue.get('stage')=='complete':break
 if now-last_snapshot>=600:
  env={**os.environ,'OPENBLAS_NUM_THREADS':'4'}
  with (BASE/'logs'/'utility_snapshot_monitor.log').open('a') as log:subprocess.run(['/home/hnyu/miniconda3/bin/python',str(CODE/'utility_snapshot.py')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  last_snapshot=time.time()
 time.sleep(60)
