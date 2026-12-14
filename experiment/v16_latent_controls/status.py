from env import *
from common import *
s=read(OUT/'status.json');print(json.dumps({k:s[k] for k in ['pending_fast','pending_full','selected']},ensure_ascii=False));print('RUNNING',s['running']);print('DONE',len(s['done']))
for f in sorted((OUT/'directions').glob('SSV_lr*/metadata.json')):print(f.parent.name,read(f)['positive_NLL'])
for f in sorted((OUT/'judgments').glob('I*/target_dev*.jsonl')):
 rs=rows(f);expected=64 if 'fast' in f.name else 128
 if len(rs)==expected:print(f.parent.name,f.stem,'FCR',round(100*sum(r['label']=='FULL' for r in rs)/len(rs),2))
