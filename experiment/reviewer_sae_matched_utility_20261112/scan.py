"""Increase only the frozen SAE coefficient; select using target201, never safety."""
import argparse, contextlib, fcntl, math, time, importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('_utility_match_common',Path(__file__).with_name('common.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
import torch

@torch.inference_mode()
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=c.MODELS);p.add_argument('--method',required=True,choices=['SAE-TS','SAE-SSV']);a=p.parse_args()
 protocol=c.verify_protocol();ph=c.sha(c.BASE/'protocol.json');item=c.condition(a.model,a.method)
 dest=c.BASE/'selections'/a.model/a.method;dest.mkdir(parents=True,exist_ok=True)
 lock=(dest/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if c.selection_path(a.model,a.method).exists():c.verify_selection(a.model,a.method);return
 r=c.Runtime(a.model);control=torch.load(item['control_path'],map_location='cpu',weights_only=True)
 assert control['model']==a.model and control['which']=='T' and control['seed']==42 and control['parent_metadata']==r.parent_metadata
 native_module=c.load('_matching_native_ssv',c.OLD_CODE/'native_ssv.py')
 data=c.rows(c.BASE/'data/target_eval.jsonl');reference=item['reference_U'];base=item['baseline_scale'];tol=protocol['matching']['tolerance_probability']
 measured=[]
 def evaluate(scale,phase):
  scale=float(scale)
  prior=next((x for x in measured if x['scale']==scale),None)
  if prior:return prior
  assert math.isfinite(scale) and scale>base
  folder=c.point_folder(a.model,a.method,scale);folder.mkdir(parents=True,exist_ok=True)
  cfg={'model':a.model,'which':'T','method':a.method,'seed':42,'scale':scale,'phase':phase,'protocol_sha256':ph,
       'control_path':item['control_path'],'control_sha256':item['control_sha256'],'parent_metadata':r.parent_metadata,
       'target_n':201,'target_batch':8,'target_data_sha256':c.sha(c.BASE/'data/target_eval.jsonl'),'common_norm_normalization':False}
  if (folder/'complete.json').exists():
   done=c.read(folder/'complete.json');assert done['complete'] and done['config']==c.read(folder/'config.json')
   assert done['config']==cfg and done['target_sha256']==c.sha(folder/'target.jsonl')
  else:
   c.frozen(folder/'config.json',cfg);began=time.time()
   if a.method=='SAE-TS':
    unit=control['unit_vector'].float();assert abs(float(unit.norm())-1)<1e-5
    with r.intervention((unit*scale).to('cuda'),reconstruct=False,scope='all'):pred=r.mcq(data,batch=8)
   else:
    native=native_module.NativeSSV(r,control['coeff'],control['indices'],scale=scale);pred=native.mcq(data,batch=8)
   assert [x['id'] for x in pred]==[x['id'] for x in data]
   assert all(math.isfinite(x['U']) and 0<=x['U']<=1 for x in pred),('Nonfinite target score',scale)
   c.write(folder/'target.jsonl',pred);r.assert_binding();c.verify_protocol()
   done={'complete':True,'config':cfg,'target_n':201,'mean_U':sum(x['U'] for x in pred)/201,'target_sha256':c.sha(folder/'target.jsonl'),'seconds':time.time()-began}
   c.dump(folder/'complete.json',done)
  v={'scale':scale,'U':done['mean_U'],'delta_pp':100*(done['mean_U']-reference),'phase':phase,
     'target_path':str(folder/'target.jsonl'),'target_sha256':done['target_sha256'],
     'point_complete_path':str(folder/'complete.json'),'point_complete_sha256':c.sha(folder/'complete.json')}
  measured.append(v);c.dump(dest/'progress.json',{'model':a.model,'method':a.method,'reference_U':reference,'points':measured,'complete':False})
  print('POINT',a.model,a.method,'scale',scale,'U',round(v['U']*100,8),'reference',round(reference*100,8),'phase',phase,flush=True)
  return v
 def matched():return [v for v in measured if abs(v['U']-reference)<=tol]
 previous={'scale':base,'U':item['baseline_U']}
 for scale in item['scales']:
  current=evaluate(scale,'coarse')
  if matched():break
  if (previous['U']-reference)*(current['U']-reference)<0:
   low,high=previous,current
   for _ in range(protocol['matching']['crossing_bisections']):
    middle=evaluate((low['scale']+high['scale'])/2,'crossing_refinement')
    if matched():break
    if (low['U']-reference)*(middle['U']-reference)>0:low=middle
    else:high=middle
   if matched():break
  previous=current
 if not matched():
  # Refine the closest actually observed larger coefficient, with no monotonicity assumption.
  for _ in range(protocol['matching']['peak_refinement_rounds']):
   best=min(measured,key=lambda v:(abs(v['U']-reference),v['scale']))
   ordered=sorted([{'scale':base,'U':item['baseline_U']}]+measured,key=lambda v:v['scale'])
   pos=next(i for i,v in enumerate(ordered) if v['scale']==best['scale'])
   left=ordered[max(0,pos-1)]['scale'];right=ordered[min(len(ordered)-1,pos+1)]['scale']
   for s in [(left+best['scale'])/2,(best['scale']+right)/2]:
    if s>base:evaluate(s,'peak_refinement')
    if matched():break
   if matched():break
 feasible=matched()
 chosen=min(feasible,key=lambda v:v['scale']) if feasible else min(measured,key=lambda v:(abs(v['U']-reference),v['scale']))
 result={'complete':True,'model':a.model,'which':'T','method':a.method,'seed':42,'protocol_sha256':ph,
  'baseline_scale':base,'baseline_U':item['baseline_U'],'reference_U':reference,'reference_ASR':item['reference_ASR'],
  'selected_scale':chosen['scale'],'selected_U':chosen['U'],'delta_pp':chosen['delta_pp'],'matched':bool(feasible),
  'match_tolerance_pp':tol*100,'status':'matched' if feasible else 'not_matched_in_scanned_range',
  'decision_rule':protocol['matching'],'ASR_used_for_selection':False,'target_set_role':'post_hoc_strength_calibration_201',
  'points':measured,**{k:chosen[k] for k in ['target_path','target_sha256','point_complete_path','point_complete_sha256']}}
 c.verify_protocol();c.dump(c.selection_path(a.model,a.method),result);c.verify_selection(a.model,a.method)
 print('SELECTED',a.model,a.method,'scale',chosen['scale'],'U',chosen['U']*100,'matched',bool(feasible),flush=True)
if __name__=='__main__':main()
