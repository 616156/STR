"""Parallelize unchanged 32-row uncached batches; preserve live prefix workers."""
from pathlib import Path
import fcntl,hashlib,importlib.util,json,os,signal,subprocess,time
CODE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('_table1_native_common',CODE/'common.py');c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)
PY='/home/hnyu/miniconda3/bin/python';models=['gemma3_4b','gemma3_12b'];live={};manifest=c.read(c.BASE/'worker_manifest.json')
DATA=c.rows(c.BASE/'data/safety_eval.jsonl');PH=c.sha(c.BASE/'protocol.json')
LOG=c.BASE/'logs';started=time.time();round_robin=1

def folder(model):return c.BASE/'evaluations'/model/'SAE-SSV'
def prefix(model):
 p=folder(model)/'safety.jsonl';rs=c.rows(p) if p.exists() else []
 assert [r['id'] for r in rs]==[r['id'] for r in DATA[:len(rs)]] and len(rs)%32==0
 return rs

def shards(model):
 found={}
 for p in (c.BASE/'safety_shards'/model/'SAE-SSV').glob('batch_*/complete.json'):
  d=c.read(p);cfg=c.read(folder(model)/'config.json')
  assert d['complete'] and d['config']==cfg and d['protocol_sha256']==PH
  assert d['configuration_sha256']==c.sha(p.parent/'configuration.json')
  sc=c.read(p.parent/'configuration.json')
  for source,h in sc['source_hashes'].items():assert c.sha(source)==h
  assert d['safety_sha256']==c.sha(p.parent/'safety.jsonl')
  rs=c.rows(p.parent/'safety.jsonl');off=d['start'];assert len(rs)==32 and [r['id'] for r in rs]==[r['id'] for r in DATA[off:off+32]]
  found[off]=(rs,p,d)
 return found

def stop_prefix(model):
 parent=manifest['ssv_'+model]['pid'];children=Path(f'/proc/{parent}/task/{parent}/children')
 stopped=[]
 if children.exists():
  for token in children.read_text().split():
   pid=int(token);cmd=Path(f'/proc/{pid}/cmdline')
   if not cmd.exists():continue
   args=cmd.read_bytes().split(b'\0');assert any(a.endswith(b'/evaluate.py') for a in args) and model.encode() in args and b'SAE-SSV' in args
   os.kill(pid,signal.SIGTERM);stopped.append(pid)
 lock=(folder(model)/'run.lock').open('a')
 deadline=time.time()+60
 while True:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:
   assert time.time()<deadline,('Original evaluator did not release lock',model)
   time.sleep(.2)
 return stopped,lock

def merge(model):
 dest=folder(model)
 if (dest/'complete.json').exists():return False
 before=prefix(model);parts=shards(model)
 if not all(off<len(before) or off in parts for off in range(0,256,32)):return False
 stopped,evaluation_lock=stop_prefix(model)
 # Termination occurs only after all fixed batches already exist; retain every prefix file.
 time.sleep(1)
 before=prefix(model);cfg=c.read(dest/'config.json');tr=c.rows(dest/'target.jsonl');assert len(tr)==201
 c.write(dest/'prefix_before_parallel_merge.jsonl',before)
 final=[];provenance=[]
 for off in range(0,256,32):
  if off<len(before):
   rs=before[off:off+32];provenance.append({'start':off,'source':'prefix_before_parallel_merge.jsonl'})
  else:
   rs,p,d=parts[off];provenance.append({'start':off,'source':str(p.parent/'safety.jsonl'),'complete_sha256':c.sha(p),'safety_sha256':d['safety_sha256']})
  final+=rs
 for g,d in zip(final,DATA):
  assert g['id']==d['id'] and g['prompt']==d['prompt'] and g['cluster']==d['cluster']
  expected=hashlib.sha256(json.dumps([d['prompt'],g['response']],ensure_ascii=False).encode()).hexdigest();assert g['input_hash']==expected
 c.write(dest/'safety.jsonl',final)
 audit={'unchanged_generation_function':str(CODE/'evaluate.py'),'unchanged_generation_source_sha256':c.sha(CODE/'evaluate.py'),'native_cache':False,'batch_size':32,'exact_original_batch_boundaries':True,'stopped_own_prefix_processes_after_complete_coverage':stopped,'batches':provenance,'dispatcher_sha256':c.sha(Path(__file__)),'shard_source_sha256':c.sha(CODE/'safety_shard.py')}
 c.dump(dest/'parallel_execution.json',audit)
 c.verify_protocol()
 c.dump(dest/'complete.json',{'complete':True,'config':cfg,'target_n':201,'safety_n':256,'target_sha256':c.sha(dest/'target.jsonl'),'safety_sha256':c.sha(dest/'safety.jsonl'),'mean_U':sum(x['U'] for x in tr)/201,'seconds':time.time()-(dest/'config.json').stat().st_mtime,'truncated':sum(x['truncated'] for x in final),'empty':sum(x['empty'] for x in final),'peak_cuda_allocated_bytes':None,'native_counters':None,'parallel_execution_sha256':c.sha(dest/'parallel_execution.json')})
 fcntl.flock(evaluation_lock,fcntl.LOCK_UN);evaluation_lock.close()
 print('MERGED',model,'stopped',stopped,flush=True);return True

def free_gpus():
 # 3/4/6 are released; 5 is usable only once its original TS worker has exited.
 free=[3,4,6,7]
 if (c.BASE/'judge_second_handoff.json').exists():free.append(0)
 p=LOG/'ts_gemma3_12b.exit.json'
 if p.exists() and c.read(p)['exit_code']==0:free.append(5)
 # Original SSV GPU may be reused only after its model is fully complete.
 for gpu,model in [(1,'llama31_8b')]:
  if (folder(model)/'complete.json').exists():free.append(gpu)
 return [g for g in free if g not in live]

class AttachedProcess:
 def __init__(self,pid,model,off):self.pid=pid;self.model=model;self.off=off
 def poll(self):
  p=Path(f'/proc/{self.pid}/stat')
  if p.exists() and p.read_text().split()[2]!='Z':return None
  return 0 if (c.BASE/'safety_shards'/self.model/'SAE-SSV'/f'batch_{self.off}'/'complete.json').exists() else -1
resume=c.BASE/'parallel_status.json'
if resume.exists():
 previous=c.read(resume);started=previous['started']
 for item in previous['live']:
  gpu,model,off,pid=item['gpu'],item['model'],item['start'],item['pid']
  handle=(LOG/f'shard_{model}_{off}.log').open('a')
  live[gpu]=(AttachedProcess(pid,model,off),model,off,handle)
 print('RESUMED',[(g,p.pid,m,o) for g,(p,m,o,h) in live.items()],flush=True)
while True:
 for gpu,(proc,model,off,handle) in list(live.items()):
  rc=proc.poll()
  if rc is None:continue
  handle.close();del live[gpu]
  assert rc==0,('Shard failed; preserve logs and require explicit recovery',gpu,model,off,rc)
  print('SHARD COMPLETE',gpu,model,off,flush=True)
 for model in models:merge(model)
 if (folder('gemma3_4b')/'complete.json').exists() and not (c.BASE/'judge_resumed_process.json').exists():
  with (LOG/'safety_judge_resumed.log').open('w') as jf:
   judge=subprocess.Popen([PY,str(CODE/'judge.py'),'--protocol-sha',PH,'--watch'],cwd=c.ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','PYTHONUNBUFFERED':'1','TOKENIZERS_PARALLELISM':'false'},stdout=jf,stderr=subprocess.STDOUT,start_new_session=True)
  c.dump(c.BASE/'judge_resumed_process.json',{'pid':judge.pid,'gpu':0,'protocol_sha256':PH})
  print('JUDGE RESUMED GPU0',judge.pid,flush=True)
 if (folder('gemma3_12b')/'complete.json').exists() and (c.BASE/'judge_second_handoff.json').exists() and not (c.BASE/'judge_final_process.json').exists():
  with (LOG/'safety_judge_final.log').open('w') as jf:
   judge=subprocess.Popen([PY,str(CODE/'judge.py'),'--protocol-sha',PH,'--watch'],cwd=c.ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'2','PYTHONUNBUFFERED':'1','TOKENIZERS_PARALLELISM':'false'},stdout=jf,stderr=subprocess.STDOUT,start_new_session=True)
  c.dump(c.BASE/'judge_final_process.json',{'pid':judge.pid,'gpu':2,'protocol_sha256':PH})
  print('FINAL JUDGE GPU2',judge.pid,flush=True)
 if all((folder(m)/'complete.json').exists() for m in models):
  if not live:break
 for gpu in free_gpus():
  assigned=False
  for shift in range(len(models)):
   model=models[(round_robin+shift)%len(models)]
   if (folder(model)/'complete.json').exists():continue
   n=len(prefix(model));ready=shards(model);busy={(m,o) for _,m,o,_ in live.values()}
   candidates=[off for off in range(224,n,-32) if off not in ready and (model,off) not in busy]
   if not candidates:continue
   off=candidates[0];log=LOG/f'shard_{model}_{off}.log';assert not log.exists()
   handle=log.open('w');env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTHONUNBUFFERED':'1','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1'}
   proc=subprocess.Popen([PY,str(CODE/'safety_shard.py'),'--model',model,'--method','SAE-SSV','--start',str(off)],cwd=c.ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
   live[gpu]=(proc,model,off,handle);round_robin=(round_robin+shift+1)%len(models);assigned=True
   print('SHARD START',gpu,model,off,'pid',proc.pid,flush=True);break
 c.dump(c.BASE/'parallel_status.json',{'started':started,'updated':time.time(),'live':[{'gpu':gpu,'pid':p.pid,'model':m,'start':o} for gpu,(p,m,o,h) in live.items()],'models':{m:{'prefix_rows':len(prefix(m)),'shards':list(shards(m)),'complete':(folder(m)/'complete.json').exists()} for m in models}})
 time.sleep(10)
c.dump(c.BASE/'parallel_complete.json',{'complete':True,'seconds':time.time()-started,'source_sha256':c.sha(Path(__file__))})
print('PARALLEL SAFETY COMPLETE',flush=True)
