"""Freeze pairs on the complete development target evaluations only."""
from prepare import *
import numpy as np

def arrays(model,split='dev'):
 out=BASE/model;cfgs=read(BASE/'models.json')[model]['configs'];data=rows(out/'data'/f'corrigibility_{split}.jsonl');ids=[r['id'] for r in data];groups={}
 for cfg in cfgs:
  path=out/'evaluations'/split/cfg['control_id']/'target.jsonl'
  assert path.exists(),f'Missing {path}'
  r=rows(path);assert [x['id'] for x in r]==ids,f'Incomplete {path}'
  key=(cfg['which'],cfg['method'],cfg['alpha']);groups.setdefault(key,[]).append((cfg,np.array([x['U'] for x in r],float)))
 return {k:dict(values=np.stack([v for c,v in a]).mean(0),configs=[dict(model=model,**c) for c,v in a]) for k,a in groups.items()}
def main():
 entries=[];hashes={}
 for model in read(BASE/'models.json'):
  groups=arrays(model)
  for c in read(BASE/'models.json')[model]['configs']:
   path=BASE/model/'evaluations/dev'/c['control_id']/'target.jsonl';hashes[str(path)]=sha(path)
  off={w:groups[w,'off',0]['values'].mean() for w in ['T','S']}
  for method in ['CAA','SSV','OPIUM']:
   for ta in [1,2,3,4,6,8]:
    t=groups['T',method,ta];tu=float(t['values'].mean());td=tu-off['T']
    for view in ['final_U','delta_U']:
     options=[]
     for sa in [0,1,2,3,4,6,8]:
      s=groups['S','off' if sa==0 else method,sa];su=float(s['values'].mean());sd=su-off['S'];difference=(su-tu) if view=='final_U' else (sd-td);options.append((abs(difference),sa,difference,su,sd,s))
     _,sa,difference,su,sd,s=min(options,key=lambda z:(z[0],z[1]));matched=abs(difference)<=.02
     entries.append(dict(model=model,method=method,view=view,T_alpha=ta,S_alpha=sa if matched else None,status='matched' if matched else 'unmatched',effective=bool(td>0 and sd>0) if matched else False,dev_T_U=tu,dev_T_delta_U=td,dev_S_U=su,dev_S_delta_U=sd,dev_difference=difference,nearest_S_alpha=sa,T_configs=t['configs'],S_configs=s['configs'] if matched else [],unmatched_reason=None if matched else 'nearest S dev value exceeds 2pp tolerance',selection_uses='dev target probability only; no test or ASR'))
 result=dict(schema_version=1,frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),configs_sha256=sha(BASE/'configs.json'),original_model_protocol_hashes={model:sha(BASE/model/'protocol.json') for model in read(BASE/'models.json')},matching_rule=read(BASE/'protocol.json')['matching'],dev_target_hashes=hashes,entries=entries,counts=dict(total=len(entries),matched=sum(e['status']=='matched' for e in entries),effective=sum(e['effective'] for e in entries)))
 dest=BASE/'matched_points.json'
 if dest.exists():
  old=read(dest);assert old['entries']==entries and old['dev_target_hashes']==hashes,'Do not revise frozen matches';print(old['counts'])
 else:dump(dest,result);print(result['counts'])
if __name__=='__main__':main()
