from prepare import *
import time
for _ in range(1440):
 try:
  q=read(BASE/'queue_status.json');models=read(BASE/'models.json');done=[];progress=[]
  for key,m in models.items():
   p=Path(m['out']);gen=sum(1 for _ in (p/'evaluations/test').glob('*/complete.json'));scores=sum(1 for _ in (p/'scores/test').glob('*.complete.json'));done.append(f'{key}:生成{gen}/28,评分{scores}/28')
  for gpu,r in q.get('active',{}).items():
   if r['id'].startswith('eval_'):
    j=read(BASE/'jobs'/(r['id']+'.json'));f=Path(models[r['model']]['out'])/'evaluations/test'/j['control_id']/'safety.jsonl';n=sum(1 for _ in f.open()) if f.exists() else 0;progress.append(f'GPU{gpu}:{n}/1073')
  print(time.strftime('%H:%M:%S',time.gmtime()),q['stage'],'；'.join(done),' '.join(progress),flush=True)
  if (BASE/'complete.json').exists():break
  failed=[p.name for p in (BASE/'jobs').glob('*.json') if read(p).get('state')=='failed']
  if failed:print('FAILED',failed,flush=True);break
 except (FileNotFoundError,json.JSONDecodeError):pass
 time.sleep(45)
