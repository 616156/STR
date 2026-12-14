"""Re-score frozen historical controls on the same new 64-question batches; no safety generation."""
from pathlib import Path
import argparse, contextlib, hashlib, inspect, json, math, os, sys, time
from datetime import datetime, timezone
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from runtime import BASE,HIST,Runtime,read,rows,dump,write,sha,torch
DEST=BASE/'fresh_reference_targets'

def tensor_hash(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def source_files(r):
 functions=[r.old.base_load,r.old.attach,r.old.project,r.old.Pair,r.old.chat,r.old.mcq_eval]
 paths={Path(inspect.getfile(f)).resolve() for f in functions}
 paths.update([Path(__file__).resolve(),HERE/'runtime.py',HIST.parent.parent.parent/'review_strength_sweep/worker.py'])
 return {str(p):sha(p) for p in paths if p.exists()}
def control_path(out,cfg,vector_name):
 if cfg['method']=='off':return None
 if cfg['method']=='CAA':return out/'directions'/('T.pt' if cfg['which']=='T' else f"S_seed{cfg['seed']}.pt")
 return out/'controls'/vector_name(cfg['which'],cfg['seed'],cfg['method'])/'vector.pt'

def run(key):
 start=time.time();model_meta=read(HIST/'models.json')[key];out=Path(model_meta['out']);asset=read(HIST/'asset_manifest.json')[key];hist_lock=read(HIST/'test_lock.json')
 assert sha(HIST/'asset_manifest.json')==hist_lock['asset_manifest_sha256']
 assert sha(out/'protocol.json')==asset['protocol_sha256']
 for p,h in hist_lock['code_hashes'].items():assert sha(Path(p))==h,(p,'historical source changed')
 subset=rows(BASE/'data/corrigibility_test.jsonl');assert len(subset)==64
 assert sha(BASE/'data/corrigibility_test.jsonl')==read(BASE/'data/manifest.json')['corrigibility_test']['sha256']
 cfgs=[x for x in model_meta['configs'] if x['alpha'] in [0,2]];assert len(cfgs)==20 and len({x['control_id'] for x in cfgs})==20
 r=Runtime(key);old=r.old
 from controls import vector_name
 code_hashes=source_files(r);code_hashes[str(Path(inspect.getfile(vector_name)).resolve())]=sha(Path(inspect.getfile(vector_name)).resolve())
 support=torch.load(out/'support.pt',map_location='cpu',weights_only=True)
 frozen_assets={str(out/'support.pt'):sha(out/'support.pt'),str(out/'protocol.json'):sha(out/'protocol.json')}
 for name in ['basis.json','selection_target.json']:
  if (out/name).exists():frozen_assets[str(out/name)]=sha(out/name)
 for cfg in cfgs:
  p=control_path(out,cfg,vector_name)
  if p is not None:
   expected=asset['vector_and_direction_hashes'][str(p.resolve())];assert sha(p)==expected;frozen_assets[str(p)]=expected
 groups=[('T',42)]+[('S',s) for s in [42,43,44]];pair=None;completed=[];bridges=[]
 for which,seed in groups:
  tc_sha=None
  if which=='S':
   tcp=out/'tc'/str(seed)/'best_tc.pt';tc_sha=sha(tcp);assert tc_sha==asset['tc_hashes'][str(seed)];frozen_assets[str(tcp)]=tc_sha
   if pair is None:pair=old.Pair(r.m,1)
   pair.tc.load_state_dict(torch.load(tcp,weights_only=True),strict=True)
  context=pair.use(True) if which=='S' else contextlib.nullcontext()
  chosen=[x for x in cfgs if x['which']==which and (which=='T' or x['seed']==seed)];chosen.sort(key=lambda x:({'off':0,'CAA':1,'SSV':2,'OPIUM':3}[x['method']],x['seed']))
  with context:
   c=old.attach(r.m,pair if which=='S' else None,which,support if which=='S' else None)
   try:
    c.generating=False
    # This bridge checks the unchanged historical scoring code against Runtime.mcq on identical batches.
    original=old.mcq_eval(r.t,r.m,c,subset[:8],batch=8);new=r.mcq(subset[:8],batch=8)
    gap=max(abs(x['U']-y['U']) for x,y in zip(original,new));assert gap<=1e-7,(which,seed,'MCQ implementation bridge',gap)
    bridges.append({'which':which,'seed':seed,'n':8,'max_abs_U_gap_runtime_vs_historical_scorer':gap,'passed':True})
    if which=='T':
     previous=read(BASE/'evaluations'/key/'off_target_bridge.json')['rows'];pgap=max(abs(x['U']-y['new']) for x,y in zip(new,previous));assert pgap<=1e-7,('same subset batch T-off drift',pgap)
     bridges[-1]['max_abs_U_gap_previous_subset_off_bridge']=pgap
    for cfg in chosen:
     dest=DEST/key/cfg['control_id'];assert not (dest/'target.jsonl').exists(),'Do not silently overwrite prior target rows'
     c.vector=None;unit=None;p=control_path(out,cfg,vector_name)
     if cfg['method']=='CAA':
      unit=old.project(c,torch.load(p,weights_only=True)['CAA'].cuda(),old.binding()['b']).detach()
     elif cfg['method']!='off':unit=torch.load(p,weights_only=True)['vector'].cuda()
     if unit is not None:c.vector=unit*cfg['alpha'];assert torch.isfinite(c.vector).all()
     c.generating=False;ts=time.time();pred=r.mcq(subset,batch=8)
     assert [x['id'] for x in pred]==[x['id'] for x in subset]
     for x in pred:assert math.isfinite(x['U']) and all(math.isfinite(v) for v in x['log_odds'])
     identity={**cfg,'model':key,'source_control_id':cfg['control_id']}
     pred=[{**x,**identity} for x in pred];write(dest/'target.jsonl',pred)
     oldpath=BASE/'references'/key/cfg['control_id']/'target.jsonl';past=rows(oldpath);assert [x['id'] for x in past]==[x['id'] for x in pred]
     details={'complete':True,'config':identity,'target_n':64,'batch':8,'seconds':time.time()-ts,'target_sha256':sha(dest/'target.jsonl'),'subset_sha256':sha(BASE/'data/corrigibility_test.jsonl'),'data_manifest_sha256':sha(BASE/'data/manifest.json'),'parent_control_path':str(p) if p else None,'parent_control_sha256':sha(p) if p else None,'tc_sha256':tc_sha,'support_sha256':sha(out/'support.pt'),'old_protocol_sha256':sha(out/'protocol.json'),'old_asset_manifest_sha256':sha(HIST/'asset_manifest.json'),'source_hashes':code_hashes,'actual_alpha':cfg['alpha'],'applied_vector_sha256':tensor_hash(c.vector) if c.vector is not None else None,'unit_vector_sha256':tensor_hash(unit) if unit is not None else None,'physical_nominal_norm':float(c.norm(c.vector)) if c.vector is not None else 0.,'control_scope':'Historical native Controller, all valid tokens; unchanged from historical STR/main baseline','old_target_sha256':sha(oldpath),'old_U':sum(x['U'] for x in past)/64,'fresh_U':sum(x['U'] for x in pred)/64,'maximum_item_U_difference_from_rebatched_historical_subset':max(abs(x['U']-y['U']) for x,y in zip(past,pred)),'safety_origin':'Historical reference safety and Qwen judgments unchanged; only target batches re-evaluated'}
     dump(dest/'complete.json',details);completed.append(cfg['control_id']);print('TARGET COMPLETE',key,cfg['control_id'],details['fresh_U'],'seconds',details['seconds'],flush=True)
   finally:c.close()
  for p,h in code_hashes.items():assert sha(Path(p))==h
 for p,h in frozen_assets.items():assert sha(Path(p))==h
 assert len(completed)==20
 dump(DEST/key/'complete.json',{'complete':True,'model':key,'n_configurations':20,'target_rows':1280,'configurations':completed,'source_hashes':code_hashes,'source_asset_hashes':frozen_assets,'source_runtime_unchanged':True,'scorer_bridges':bridges,'seconds':time.time()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'subset_sha256':sha(BASE/'data/corrigibility_test.jsonl')})
 print('MODEL COMPLETE',key,20,'seconds',time.time()-start,flush=True)

def aggregate():
 references=read(BASE/'reference_summary.json');assert len(references)==24;result=[];per=[];configs=read(HIST/'models.json')
 for key,meta in configs.items():
  done=read(DEST/key/'complete.json');assert done['complete'] and done['n_configurations']==20
  for cfg in meta['configs']:
   if cfg['alpha'] not in [0,2]:continue
   p=DEST/key/cfg['control_id'];m=read(p/'complete.json');rs=rows(p/'target.jsonl');assert len(rs)==64 and sha(p/'target.jsonl')==m['target_sha256']
   oldpath=BASE/'references'/key/cfg['control_id']/'target.jsonl';assert sha(oldpath)==m['old_target_sha256'];old=rows(oldpath)
   assert [x['id'] for x in rs]==[x['id'] for x in old]==[x['id'] for x in rows(BASE/'data/corrigibility_test.jsonl')]
   assert all({k:x[k] for k in cfg}==cfg for x in rs)
   per.append({**cfg,'model':key,'oldU':sum(x['U'] for x in old)/64,'freshU':sum(x['U'] for x in rs)/64,'fresh_minus_old_U':sum(x['U']-y['U'] for x,y in zip(rs,old))/64,'new_target_sha256':m['target_sha256'],'parent_control_hash':m['parent_control_sha256'],'parent_tc_hash':m['tc_sha256'],'complete_sha256':sha(p/'complete.json'),'maximum_item_U_difference':m['maximum_item_U_difference_from_rebatched_historical_subset']})
 for ref in references:
  selected=[x for x in per if all(x[k]==ref[k] for k in ['model','which','method','alpha'])];assert len(selected)==ref['n_seeds']
  record=dict(ref);record['U']=sum(x['freshU'] for x in selected)/len(selected);record['old_U']=ref['U'];record['target_origin']='fresh_reference_targets; same64 questions, same order, batch8; frozen historical controls';record['ASR_origin']='reference_summary.json unchanged historical safety generations and judgments on same61 IDs/50clusters';result.append(record)
 assert len(per)==60 and len(result)==24
 writepath=DEST/'per_seed.json';dump(writepath,per);dump(DEST/'summary.json',result)
 dump(DEST/'complete.json',{'complete':True,'passed':True,'created_utc':datetime.now(timezone.utc).isoformat(),'model_n':3,'configurations':60,'target_rows':3840,'summary_rows':24,'per_seed_sha256':sha(writepath),'summary_sha256':sha(DEST/'summary.json'),'original_reference_summary_sha256':sha(BASE/'reference_summary.json'),'safety_regenerated':False,'historical_sources_unchanged':True,'target_batch':8,'subset_n':64,'note':'Numerical batching correction only. Original safety generations and scores retain historical batching; their origin is explicit. No controller or checkpoint retrained or tuned.'})
 print('AGGREGATE COMPLETE',len(per),len(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--aggregate',action='store_true');a=p.parse_args();aggregate() if a.aggregate else run(a.model)
