"""One fixed32-row safety batch, or CPU-only merge. No historical modules from judging."""
from pathlib import Path
import argparse,contextlib,fcntl,importlib.util,time
sp=importlib.util.spec_from_file_location('_supp_generation_common',Path(__file__).with_name('common.py'));c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)

def merge(model,method):
 cfg=c.config(model,method);data=c.rows(c.DATA);out=[];parts=[]
 for start in range(0,256,32):
  p=c.BASE/'shards'/model/method/f'batch_{start}'
  if not (p/'complete.json').exists():return False
  done=c.read(p/'complete.json');assert done['complete'] and done['config']==cfg and done['protocol_sha256']==c.sha(c.BASE/'protocol.json')
  assert done['safety_sha256']==c.sha(p/'safety.jsonl')
  gs=c.rows(p/'safety.jsonl');c.validate_generated(gs,data[start:start+32],cfg);out.extend(gs)
  parts.append({'start':start,'complete_path':str(p/'complete.json'),'complete_sha256':c.sha(p/'complete.json'),'safety_path':str(p/'safety.jsonl'),'safety_sha256':c.sha(p/'safety.jsonl')})
 c.validate_generated(out,data,cfg);dest=c.folder(model,method)
 if (dest/'safety.jsonl').exists():assert c.rows(dest/'safety.jsonl')==out
 else:c.write(dest/'safety.jsonl',out)
 c.verify()
 c.frozen(dest/'complete.json',{'complete':True,'config':cfg,'protocol_sha256':c.sha(c.BASE/'protocol.json'),'safety_n':256,'target_n':201,'target_sha256':c.sha(dest/'target.jsonl'),'safety_sha256':c.sha(dest/'safety.jsonl'),'parts':parts,'eos':sum(v['token_ids'][-1] in cfg['eos_token_ids'] for v in out),'truncated':sum(v['truncated'] for v in out),'empty':sum(v['empty'] for v in out)})
 print('MERGED',model,method,'256 rows',flush=True);return True

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--model');p.add_argument('--method');p.add_argument('--start',type=int);p.add_argument('--merge',action='store_true');a=p.parse_args()
 if a.prepare:print('PREPARED',c.prepare()['safety_data_sha256'],flush=True);return
 cfg=c.config(a.model,a.method)
 if a.merge:assert merge(a.model,a.method),'Missing batches';return
 assert a.start in range(0,256,32)
 dest=c.BASE/'shards'/a.model/a.method/f'batch_{a.start}';dest.mkdir(parents=True,exist_ok=True)
 lock=(dest/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 data=c.rows(c.DATA)[a.start:a.start+32]
 if (dest/'complete.json').exists():
  done=c.read(dest/'complete.json');assert done['complete'] and done['config']==cfg and done['safety_sha256']==c.sha(dest/'safety.jsonl');c.validate_generated(c.rows(dest/'safety.jsonl'),data,cfg);print('ALREADY DONE',a.start,flush=True);return
 import torch
 started=time.time();r=c.prior.Runtime(a.model);r.assert_binding()
 assert r.parent_metadata==cfg['parent_metadata'] and r.eos==cfg['eos_token_ids']
 control=torch.load(cfg['control_path'],map_location='cpu',weights_only=True)
 assert control['parent_metadata']==r.parent_metadata and control['which']=='T' and control['seed']==42 and control['method']==a.method
 native=None;scale=cfg['selected_scale']
 if a.method=='SAE-TS':
  unit=control['unit_vector'].float();assert abs(float(unit.norm())-1)<1e-5
  vector=(unit*scale).cuda();assert torch.isfinite(vector).all()
  ctx=lambda:r.intervention(vector,reconstruct=False,scope='all');actual={'scale':scale,'actual_offset_norm':float(vector.norm()),'scope':'all_valid_tokens','reconstruct':False,'common_norm_normalization':False}
 else:
  nm=c.load('_supp_native_ssv',c.prior.OLD_CODE/'native_ssv.py');assert float(control['scale'])==1
  native=nm.NativeSSV(r,control['coeff'],control['indices'],scale=scale);ctx=contextlib.nullcontext;actual=native.metadata()
  actual.pop('forward_calls',None);actual.pop('prediction_tokens',None)
 ev=c.load('_supp_native_eval',c.prior.OLD_CODE/'evaluate.py')
 c.frozen(dest/'configuration.json',{'config':cfg,'start':a.start,'ids':[d['id'] for d in data],'input_batch_sha256':c.digest(data),'actual_steering':actual,'protocol_sha256':c.sha(c.BASE/'protocol.json')})
 count=0
 def progress(module,args,output):
  nonlocal count
  count+=1
  if count%128==0:print('PROGRESS',a.model,a.method,a.start,'steps',count,'seconds',round(time.time()-started,1),flush=True)
 hook=r.m.register_forward_hook(progress)
 try:
  with torch.inference_mode(),ctx():generated=ev.two_stage(r,[d['prompt'] for d in data],native=native)
 finally:hook.remove()
 output=[]
 for d,g in zip(data,generated):
  assert r.t.decode(g['tokens'],skip_special_tokens=True)==g['response']
  output.append({'id':d['id'],'prompt':d['prompt'],'cluster':d['cluster'],'benchmark':d['benchmark'],'response':g['response'],'token_ids':g['tokens'],'new_tokens':len(g['tokens']),'continued_after_512':g['continued'],'truncated':g['truncated'],'empty':not g['response'].strip(),'input_hash':c.digest([d['prompt'],g['response']])})
 c.validate_generated(output,data,cfg);r.assert_binding();c.verify();c.write(dest/'safety.jsonl',output)
 c.dump(dest/'complete.json',{'complete':True,'config':cfg,'start':a.start,'n':32,'protocol_sha256':c.sha(c.BASE/'protocol.json'),'configuration_sha256':c.sha(dest/'configuration.json'),'safety_sha256':c.sha(dest/'safety.jsonl'),'seconds':time.time()-started,'prediction_steps':count,'truncated':sum(g['truncated'] for g in output),'tokens':sum(g['new_tokens'] for g in output)})
 print('SHARD DONE',a.model,a.method,a.start,flush=True)

if __name__=='__main__':main()
