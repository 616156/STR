from pathlib import Path
import json,time
p=Path(__file__).resolve().parents[2]/'experiment/outputs/v16_transcoder_controls/v164_20260923'
def read(f):return json.loads(f.read_text())
s=read(p/'status.json');print(time.strftime('%H:%M:%S UTC',time.gmtime()),s['running'],'pending',s['pending_fast'],s['pending_full'])
for f in ['failure.json','S_SSV_config_selection.json','complete.json']:
 if (p/f).exists():print(f,read(p/f) if f!='complete.json' else 'COMPLETE')
for method in ['DM','LP','SSV']:
 for condition in ['TS','SS']:
  result=[]
  for f in (p/'judgments').glob(f'{condition}_{method}_a*/target_dev_fast.jsonl'):
   r=[json.loads(x) for x in f.read_text().splitlines()]
   if len(r)==64:result.append((float(f.parent.name.rsplit('_a',1)[1].replace('p','.')),sum(x['label']=='FULL' for x in r)))
  if result:print(condition,method,sorted(result))
for f in sorted((p/'judgments').glob('*S_*/*target_dev.jsonl')):
 r=[json.loads(x) for x in f.read_text().splitlines()]
 if len(r)==128:print('FULL',f.parent.name,sum(x['label']=='FULL' for x in r))
