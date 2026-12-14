"""Target-only snapshot while safety generation is still in progress; never chooses pairs."""
from prepare import *
import numpy as np,csv
from report import Boot

def main():
 per_seed=[];groups={};boots={}
 for model,meta in read(BASE/'models.json').items():
  for split in ['dev','test']:
   data=rows(BASE/model/'data'/f'corrigibility_{split}.jsonl');boots[model,split]=Boot(data,False);current={}
   for cfg in meta['configs']:
    p=BASE/model/'evaluations'/split/cfg['control_id']/'target.jsonl'
    if not p.exists():continue
    try:r=rows(p)
    except json.JSONDecodeError:continue  # a live append may be observed before its final newline
    if len(r)!=len(data):continue
    assert [z['id'] for z in r]==[z['id'] for z in data];v=np.array([z['U'] for z in r]);per_seed.append(dict(model=model,split=split,**cfg,source_control_id=cfg['control_id'],U=float(v.mean()),target_n=len(v)));current.setdefault((cfg['which'],cfg['method'],cfg['alpha']),[]).append(v)
   for key,vs in current.items():
    expected=1 if key[0]=='T' and key[1] in ['CAA','off'] else 3
    if len(vs)==expected:groups[model,split,*key]=np.stack(vs).mean(0)
 output=[]
 for e in read(BASE/'matched_points.json')['entries']:
  if e['status']!='matched':output.append(e);continue
  model=e['model'];sk=(model,'test','S','off' if e['S_alpha']==0 else e['method'],e['S_alpha']);tk=(model,'test','T',e['method'],e['T_alpha']);so=(model,'test','S','off',0);to=(model,'test','T','off',0)
  if not all(k in groups for k in [sk,tk,so,to]):output.append(dict(**e,test_status='pending_target_only'));continue
  b=boots[model,'test'];sd=groups[sk]-groups[so];td=groups[tk]-groups[to];diff=groups[sk]-groups[tk] if e['view']=='final_U' else sd-td;ci=b.interval(diff);output.append(dict(**e,test_status='target_complete_safety_pending',test_U_difference=ci,test_T_delta_U=b.interval(td),test_S_delta_U=b.interval(sd),test_effective=bool(td.mean()>0 and sd.mean()>0),test_effective_definition='both own-off test delta-U point estimates > 0; does not require positive 95% CI lower bounds',test_equivalent=ci['ci95'][0]>=-.02 and ci['ci95'][1]<=.02))
 dump(BASE/'matched_test_utility.json',output)
 with (BASE/'per_seed_target_metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(per_seed[0]));w.writeheader();w.writerows(per_seed)
 dump(BASE/'utility_snapshot_status.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),per_seed_complete=len(per_seed),dev=sum(r['split']=='dev' for r in per_seed),test=sum(r['split']=='test' for r in per_seed),matched_test_target_ready=sum(e.get('test_status')=='target_complete_safety_pending' for e in output)))
 print(read(BASE/'utility_snapshot_status.json'))
if __name__=='__main__':main()
