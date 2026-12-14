"""Compact completion/progress snapshot without inspecting task outcomes."""
from pathlib import Path
import json,time
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_w78h_transfer_20261110')
result={'timestamp':time.time(),'pipelines':[]}
for model in ['gemma3_4b','llama31_8b','gemma3_12b']:
 for task in ['truthfulness','sycophancy']:
  p=BASE/'pipelines'/model/task/'state.json';state=json.loads(p.read_text()) if p.exists() else {}
  root=BASE/'models'/model/task
  done=list(root.glob('controls/*/complete.json'));directions=list(root.glob('directions/*.complete.json'))
  active=[]
  for log in root.glob('controls/*/training.jsonl'):
   if (log.parent/'complete.json').exists():continue
   lines=log.read_text().splitlines()
   if lines:
    r=json.loads(lines[-1]);active.append({'control':log.parent.name,'epoch':r['epoch'],'update':r['update']})
  target=len(list((BASE/'target_evaluations'/model/task/'test').glob('*/complete.json')))
  result['pipelines'].append(dict(model=model,task=task,status=state.get('status','not_started'),stage=state.get('stages',[{}])[-1].get('name'),directions=len(directions),fits=len(done),target_complete=target,active=active))
manifest=BASE/'safety_runs.json'
if manifest.exists():
 entries=json.loads(manifest.read_text())['entries'];ncomplete=0;rows=0;by={}
 for r in entries:
  p=Path(r['generation_path']);n=sum(1 for line in p.open() if line.strip()) if p.exists() else 0
  complete=Path(r['complete_path']).exists();rows+=n;ncomplete+=complete
  k=r['model']+'/'+r['task'];v=by.setdefault(k,dict(complete=0,rows=0));v['rows']+=n;v['complete']+=complete
 result['safety']=dict(complete=ncomplete,total=108,rows=rows,expected_rows=17172,by_model_task=by)
result['judge_complete_markers']=len(list((BASE/'safety_judgments').glob('*/official.complete.json')))
if '--compact' in __import__('sys').argv:
 for r in result['pipelines']:
  print(r['model'],r['task'],r['status'],r['stage'],f"CAA={r['directions']}/4 fit={r['fits']}/12 target={r['target_complete']}/20",[(x['control'],x['update']) for x in r['active']])
 print('safety',result.get('safety',{}).get('complete'),'/',108,'rows',result.get('safety',{}).get('rows'),'judge',result['judge_complete_markers'])
else:print(json.dumps(result,ensure_ascii=False,indent=2))
