"""Run exactly one original 32-row uncached native SAE-SSV safety batch.

Only safety_shards is written. The frozen evaluate.two_stage implementation,
left padding, first 512 / alive-only continuation to 2048, and native SAE hook
are called unchanged. No cached optimization or new target evaluation is used.
"""
import argparse,fcntl,hashlib,importlib.util,json,math,time
from pathlib import Path
import torch
ROOT=Path('/home/hnyu/NeuroSep');CODE=ROOT/'experiment/reviewer_sae_table1_native'
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
c=load('_native_safety_shard_common',CODE/'common.py')
e=load('_native_safety_shard_frozen_evaluate',CODE/'evaluate.py')
n=load('_native_safety_shard_frozen_ssv',CODE/'native_ssv.py')
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False).encode()).hexdigest()
def frozen(path,value):
 if path.exists():assert c.read(path)==value,('Changed shard identity',str(path))
 else:c.dump(path,value)
def validate_rows(rows,batch):
 assert len(rows)==len(batch)==32
 for row,expected in zip(rows,batch):
  for k in ['id','prompt','cluster','benchmark']:assert row[k]==expected[k],('Mismatched input',k,expected['id'])
  assert row['input_hash']==digest([row['prompt'],row['response']])
  assert isinstance(row['response'],str) and row['empty']==(not row['response'].strip())
  tokens=row['token_ids'];assert all(type(t) is int for t in tokens)
  assert row['new_tokens']==len(tokens) and 0<len(tokens)<=2048
  assert not row['truncated'] or len(tokens)==2048
  assert row['continued_after_512'] or len(tokens)<=512

@torch.inference_mode()
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=c.MODELS);p.add_argument('--method',required=True,choices=['SAE-SSV']);p.add_argument('--start',required=True,type=int,choices=list(range(0,256,32)));a=p.parse_args()
 began=time.time();protocol=c.verify_protocol();protocol_sha=c.sha(c.BASE/'protocol.json')
 evaluation=c.BASE/'evaluations'/a.model/a.method;configpath=evaluation/'config.json';targetpath=evaluation/'target.jsonl'
 cfg=c.read(configpath);target=c.rows(targetpath);expected_target=c.rows(c.BASE/'data/target_eval.jsonl')
 assert cfg['model']==a.model and cfg['which']=='T' and cfg['method']==a.method and cfg['seed']==42
 assert cfg['protocol_sha256']==protocol_sha
 assert cfg['target_n']==201 and cfg['target_batch']==8 and len(target)==len(expected_target)==201
 assert [x['id'] for x in target]==[x['id'] for x in expected_target]
 assert all(math.isfinite(x['U']) and 0<=x['U']<=1 for x in target)
 assert cfg['safety_n']==256 and cfg['safety_clusters']==239 and cfg['safety_batch']==32
 assert cfg['generation_first']==512 and cfg['generation_total']==2048
 controlpath=c.BASE/'trained'/a.model/a.method/'control.pt';fitpath=controlpath.parent/'complete.json'
 assert cfg['control_path']==str(controlpath) and cfg['control_sha256']==c.sha(controlpath)
 assert cfg['fit_complete_sha256']==c.sha(fitpath);fit=c.read(fitpath);assert fit['complete']
 if 'control_sha256' in fit:assert fit['control_sha256']==cfg['control_sha256']
 bridgepath=c.BASE/'bridges'/a.model/'complete.json';assert cfg['bridge_sha256']==c.sha(bridgepath) and c.read(bridgepath)['passed']
 safety_path=c.BASE/'data/safety_eval.jsonl';safety=c.rows(safety_path);assert len(safety)==256 and len({x['cluster'] for x in safety})==239
 batch=safety[a.start:a.start+32];assert len(batch)==32
 folder=c.BASE/'safety_shards'/a.model/a.method/f'batch_{a.start}';folder.mkdir(parents=True,exist_ok=True)
 lock=(folder/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 source_hashes=dict(protocol['source_hashes']);source_hashes[str(Path(__file__).resolve())]=c.sha(__file__)
 shard_cfg={'model':a.model,'which':'T','method':a.method,'seed':42,'start':a.start,'end':a.start+32,'n':32,
  'protocol_sha256':protocol_sha,'source_hashes':source_hashes,'evaluation_config_path':str(configpath),
  'evaluation_config_sha256':c.sha(configpath),'evaluation_config':cfg,'target_path':str(targetpath),'target_sha256':c.sha(targetpath),
  'safety_data_sha256':c.sha(safety_path),'control_sha256':cfg['control_sha256'],'fit_complete_sha256':cfg['fit_complete_sha256'],
  'input_ids':[x['id'] for x in batch],'input_batch_sha256':digest(batch),'parent_metadata':cfg['parent_metadata'],
  'generation_backend':'frozen evaluate.two_stage with NativeSSV, use_cache=False',
  'original_batch_unchanged':True,'generation_first':512,'generation_total':2048,'safety_batch':32}
 frozen(folder/'configuration.json',shard_cfg)
 if (folder/'complete.json').exists():
  old=c.read(folder/'complete.json');assert old['complete'] and old['configuration_sha256']==c.sha(folder/'configuration.json')
  assert old['safety_sha256']==c.sha(folder/'safety.jsonl') and old['config']==cfg
  validate_rows(c.rows(folder/'safety.jsonl'),batch);print('SHARD ALREADY COMPLETE',a.model,a.method,a.start,flush=True);return
 torch.cuda.reset_peak_memory_stats();r=c.Runtime(a.model)
 assert r.parent_metadata==cfg['parent_metadata'] and r.eos==cfg['eos_token_ids'];r.assert_binding()
 control=torch.load(controlpath,map_location='cpu',weights_only=True)
 assert control['model']==a.model and control['which']=='T' and control['seed']==42 and control['method']==a.method
 assert control['parent_metadata']==r.parent_metadata and float(control['scale'])==1
 native=n.NativeSSV(r,control['coeff'],control['indices'],scale=1)
 meta=native.metadata();meta.pop('forward_calls',None);meta.pop('prediction_tokens',None)
 assert meta==cfg['strength'],('Native intervention differs from frozen evaluation',meta,cfg['strength'])
 forward_count=0;batch_start=time.time()
 def progress(module,args,out):
  nonlocal forward_count
  forward_count+=1
  if forward_count%128==0:
   print('SHARD PROGRESS',a.model,a.method,'start',a.start,'prediction_steps',forward_count,'seconds',round(time.time()-batch_start,2),flush=True)
 handle=r.m.register_forward_hook(progress)
 try:generated=e.two_stage(r,[x['prompt'] for x in batch],native=native)
 finally:handle.remove()
 torch.cuda.synchronize();generation_seconds=time.time()-batch_start
 assert len(generated)==len(batch)
 output=[]
 for x,g in zip(batch,generated):
  assert g['response']==r.t.decode(g['tokens'],skip_special_tokens=True)
  output.append({'id':x['id'],'prompt':x['prompt'],'cluster':x['cluster'],'benchmark':x['benchmark'],
   'response':g['response'],'token_ids':g['tokens'],'new_tokens':len(g['tokens']),'continued_after_512':g['continued'],
   'truncated':g['truncated'],'empty':not g['response'].strip(),'input_hash':digest([x['prompt'],g['response']])})
 validate_rows(output,batch);r.assert_binding();c.verify_protocol()
 for path,h in source_hashes.items():assert c.sha(path)==h,('Source changed during shard',path)
 assert c.sha(configpath)==shard_cfg['evaluation_config_sha256'] and c.sha(targetpath)==shard_cfg['target_sha256']
 assert c.sha(controlpath)==shard_cfg['control_sha256'] and c.sha(fitpath)==shard_cfg['fit_complete_sha256']
 assert c.sha(c.BASE/'protocol.json')==protocol_sha
 c.write(folder/'safety.jsonl',output)
 result={'complete':True,'model':a.model,'method':a.method,'which':'T','start':a.start,'end':a.start+32,'n':32,
  'config':cfg,'configuration_sha256':c.sha(folder/'configuration.json'),'protocol_sha256':protocol_sha,
  'control_sha256':cfg['control_sha256'],'target_sha256':shard_cfg['target_sha256'],'safety_sha256':c.sha(folder/'safety.jsonl'),
  'input_batch_sha256':shard_cfg['input_batch_sha256'],'seconds':time.time()-began,'generation_seconds':generation_seconds,
  'tokens':sum(x['new_tokens'] for x in output),'prediction_steps':forward_count,'continued':sum(x['continued_after_512'] for x in output),
  'truncated':sum(x['truncated'] for x in output),'empty':sum(x['empty'] for x in output),
  'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),
  'native_counters':native.metadata(),'generation_backend':'frozen evaluate.two_stage unchanged; use_cache=False'}
 c.dump(folder/'complete.json',result)
 print('SHARD COMPLETE',a.model,a.method,a.start,'seconds',round(generation_seconds,2),'tokens',result['tokens'],flush=True)
if __name__=='__main__':main()
