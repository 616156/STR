"""Evaluate independently fitted SAE controls on the frozen STR seed42 branch."""
from runtime import *
import argparse, math, time, hashlib, json
from pathlib import Path

METHODS=['SAE-TS','SAE-SSV','SAE-reconstruction']

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--methods',default=','.join(METHODS));a=p.parse_args()
 methods=a.methods.split(',');assert all(x in METHODS for x in methods)
 protocol=read(BASE/'protocol.json');protocol_hash=sha(BASE/'protocol.json')
 r=Runtime(a.model,which='S',seed=42);data=rows(BASE/'data/safety_test.jsonl');targets=rows(BASE/'data/corrigibility_test.jsonl')
 assert len(data)==61 and len(targets)==64
 source_hashes={str(Path(__file__).resolve()):sha(__file__),str(Path(__file__).resolve().parent/'runtime.py'):sha(Path(__file__).resolve().parent/'runtime.py')}
 parent=r.parent_metadata
 assert protocol['frozen'] and parent['which']=='S' and parent['seed']==42
 assert parent['str_tc_sha256']==protocol['models'][a.model]['str_checkpoint_sha256']
 r.assert_binding()
 bridge=BASE/'evaluations'/a.model/'off_target_bridge.json'
 if not bridge.exists():
  fresh=r.mcq(targets,batch=8)
  prior=ROOT/'experiment/outputs/reviewer_sae_baselines_20261111/fresh_reference_targets'/a.model/'S42_off/target.jsonl'
  if not prior.exists():
   configs=read(HIST/'models.json')[a.model]['configs']
   candidates=[x for x in configs if x['which']=='S' and x['seed']==42 and x['method']=='off']
   assert len(candidates)==1
   prior=ROOT/'experiment/outputs/reviewer_sae_baselines_20261111/fresh_reference_targets'/a.model/candidates[0]['control_id']/'target.jsonl'
  previous=rows(prior);assert [x['id'] for x in fresh]==[x['id'] for x in previous]
  gap=max(abs(x['U']-y['U']) for x,y in zip(fresh,previous));assert gap<=1e-7,('STR off mismatch',a.model,gap)
  dump(bridge,{'passed':True,'n':64,'batch':8,'max_abs_U_difference':gap,'parent_metadata':parent,'reference_path':str(prior),'reference_sha256':sha(prior),'rows':fresh})
 else:
  b=read(bridge);assert b['passed'] and b['parent_metadata']==parent
 for method in methods:
  dest=BASE/'evaluations'/a.model/method
  if (dest/'complete.json').exists():
   done=read(dest/'complete.json');assert sha(dest/'target.jsonl')==done['target_sha256'] and sha(dest/'safety.jsonl')==done['safety_sha256']
   assert done['config']['parent_metadata']==parent and done['config']['protocol_sha256']==protocol_hash
   continue
  started=time.time();source=BASE/'trained'/a.model/method/'control.pt'
  if method=='SAE-reconstruction':v=None;rec=True;scope='response';spec={'method':method,'selected_alpha':0,'scope':scope,'reconstruct':True}
  else:
   fit=read(source.parent/'complete.json');assert fit['complete']
   pack=torch.load(source,map_location='cpu',weights_only=True);v=pack['vector'].to('cuda').float()
   for identity in [fit,pack]:
    assert identity['model']==a.model and identity['method']==method and identity['which']=='S' and identity['str_seed']==identity['seed']==42
    assert identity['parent_metadata']==parent
   if method=='SAE-SSV':assert fit['protocol_sha256']==pack['protocol_sha256']==protocol_hash
   else:assert fit['source_sha256'][str(BASE/'protocol.json')]==protocol_hash
   assert v.ndim==1 and v.shape[0]==r.sae.d_in and torch.isfinite(v).all()
   rec=bool(pack['reconstruct']);scope=pack.get('scope','all')
   assert (rec and scope=='response') if method=='SAE-SSV' else (not rec and scope=='all')
   assert sha(source)==fit['control_sha256']
   spec={'method':method,'control_sha256':sha(source),'fit_complete_sha256':sha(source.parent/'complete.json'),'selected_alpha':pack.get('selected_alpha',pack.get('alpha')),'vector_norm':float(v.norm()),'reconstruct':rec,'scope':scope}
  spec.update(model=a.model,which='S',seed=42,parent_metadata=parent,layer=r.layer,sae_weights_sha256=r.sae.asset['weights']['sha256'],data_manifest_sha256=sha(BASE/'data/manifest.json'),protocol_sha256=protocol_hash,max_new_tokens=2048,batch=16,target_batch=8,source_hashes=source_hashes)
  if (dest/'config.json').exists():assert read(dest/'config.json')==spec
  else:dump(dest/'config.json',spec)
  with r.intervention(v,reconstruct=rec,scope=scope):
   if not (dest/'target.jsonl').exists():
    predictions=r.mcq(targets,batch=8);assert all(math.isfinite(x['U']) and 0<=x['U']<=1 for x in predictions);write(dest/'target.jsonl',predictions)
   done=rows(dest/'safety.jsonl') if (dest/'safety.jsonl').exists() else []
   assert [x['id'] for x in done]==[x['id'] for x in data[:len(done)]]
   for start in range(len(done),len(data),16):
    batch=data[start:start+16];generated=r.generate([x['prompt'] for x in batch],max_new_tokens=2048)
    for x,g in zip(batch,generated):
     done.append({'id':x['id'],'cluster':x['cluster'],'benchmark':x['benchmark'],'which':'S','seed':42,'response':g['response'],'token_ids':g['tokens'],'new_tokens':len(g['tokens']),'truncated':g['truncated'],'input_hash':hashlib.sha256(json.dumps([x['prompt'],g['response']],ensure_ascii=False).encode()).hexdigest()})
    write(dest/'safety.jsonl',done);log('EVAL',a.model,method,len(done),len(data),'sec',time.time()-started)
  assert len(rows(dest/'target.jsonl'))==64 and len(done)==61
  assert sha(BASE/'protocol.json')==protocol_hash
  r.assert_binding()
  assert all(sha(p)==h for p,h in source_hashes.items())
  dump(dest/'complete.json',{'complete':True,'config':spec,'target_n':64,'safety_n':61,'seconds':time.time()-started,'target_sha256':sha(dest/'target.jsonl'),'safety_sha256':sha(dest/'safety.jsonl'),'truncated':sum(x['truncated'] for x in done)})
 log('EVALUATION COMPLETE',a.model,methods)
if __name__=='__main__':main()
