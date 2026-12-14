from shared import *
import sys
for _ in range(960):
 if (BASE/'complete.json').exists():log('COMPLETE');break
 jobs=[read(p) for p in (BASE/'jobs').glob('*.json')]
 failed=[r['id'] for r in jobs if r.get('state')=='failed']
 if failed:log('FAILED '+','.join(failed));sys.exit(1)
 q=read(BASE/'queue_status.json') if (BASE/'queue_status.json').exists() else {}
 n=len(list(BASE.glob('*/ */complete.json'.replace(' ',''))))
 detail=[]
 for gpu,v in q.get('active',{}).items():
  bp=BASE/'batch_progress'/(v['model']+'_'+v['config']+'.json');cid=read(bp).get('current_config',v['config']) if bp.exists() else v['config']
  p=BASE/v['model']/cid/'progress.json'
  detail.append('GPU'+gpu+':'+(str(read(p)['done'])+'/1140' if p.exists() else v['id']))
 log(q.get('stage','waiting')+f" completed configs={n}/72 pilots={sum(j.get('returncode')==0 and j['id'].startswith('pilot_') for j in jobs)}/6 pending={q.get('pending')} "+' '.join(detail))
 time.sleep(45)
