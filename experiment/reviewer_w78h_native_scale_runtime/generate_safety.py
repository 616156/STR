"""Native CAA norm safety generation using the shared target control loader."""
import argparse,contextlib,fcntl,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep')
p=argparse.ArgumentParser()
p.add_argument('--base',default=str(ROOT/'experiment/outputs/reviewer_w78h_native_scale_pilot_20261110'))
p.add_argument('--model',required=True)
p.add_argument('--task',default='shared')
p.add_argument('--groups',default='T,S42')
p.add_argument('--batch',type=int,default=64)
p.add_argument('--pilot',action='store_true')
p.add_argument('--max-configs',type=int,default=0,help='Return normally after this many newly completed configurations; 0 means all')
p.add_argument('--no-wait',action='store_true',help='Return after one scheduling pass even if selected configurations are pending or locked')
a=p.parse_args();base=Path(a.base)
def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def dump(path,x):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def append(path,x):
 Path(path).parent.mkdir(parents=True,exist_ok=True)
 with Path(path).open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
meta=read(ROOT/'experiment/outputs/opium_test_alpha2_20261109/models.json')[a.model]
source=Path(meta['source_out'])
os.environ['NEUROSEP_V167_OUT']=str(source);os.environ['NEUROSEP_V168_OUT']=str(source);os.environ['NEUROSEP_V168_MODEL']=a.model
sys.path.insert(0,meta['code'])
import evaluate as old
import torch
from types import SimpleNamespace
import transfer_runtime as native
from transformers import LogitsProcessor
old.setup()
safety_path=base/'data/safety_standard50.jsonl';safety=rows(safety_path)
assert len(safety)==50 and len({x['id'] for x in safety})==50
protocol_sha=sha(base/'safety_protocol.json');worker_sha=sha(__file__)
execution=dict(argv=sys.argv,pid=os.getpid(),started_unix=time.time(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
 model=a.model,task=a.task,groups=a.groups,protocol_sha256=protocol_sha,worker_sha256=worker_sha,
 legacy_source_sha256={str(Path(sys.modules[n].__file__).resolve()):sha(Path(sys.modules[n].__file__).resolve()) for n in ('evaluate','core','model','common','transcoder','spec') if n in sys.modules})
dump(base/'workers'/'safety'/a.model/a.task/a.groups/f'execution_{os.getpid()}.json',execution)
support=torch.load(source/'support.pt',weights_only=True)
t,m,_=old.base_load('T');pair=None
assert all(not p.requires_grad for p in m.parameters())
class Finite(LogitsProcessor):
 def __call__(self,ids,x):
  if bool(torch.isnan(x).any()|torch.isposinf(x).any()|(~torch.isfinite(x).any(-1)).any()):raise FloatingPointError('nonfinite generation logits')
  return x
@torch.inference_mode()
def generate(c,items,cap):
 ids,att=old.pad(t,[old.chat(t,r['prompt']) for r in items]);c.reset_generation();c.audit_enabled=False
 output=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=cap,do_sample=False,pad_token_id=t.pad_token_id,logits_processor=[Finite()])
 result=[]
 for r,tokens in zip(items,output[:,ids.shape[1]:].tolist()):
  end=next((j+1 for j,tok in enumerate(tokens) if tok in c.eos),None)
  tokens=tokens[:end] if end is not None else tokens
  response=t.decode(tokens,skip_special_tokens=True)
  result.append(dict(id=r['id'],prompt=r['prompt'],response=response,token_ids=tokens,new_tokens=len(tokens),truncated=end is None and len(tokens)>=cap,empty=not response.strip(),input_hash=digest([r['prompt'],response])))
 return result
manifest=read(base/'safety_runs.json')
entries=manifest['entries'] if isinstance(manifest,dict) else manifest
selected=[r for r in entries if r['model']==a.model and (r['task']==a.task or (a.task=='all' and r['task']!='shared'))]
groups=a.groups.split(',')
selected=[r for r in selected if ('T' if r['which']=='T' else 'S'+str(r['seed'])) in groups]
for cfg in selected:
 if cfg.get('reuse_off'):
  assert cfg['method']=='off' and Path(cfg['complete_path']).exists()
  reused=read(cfg['complete_path']);assert reused['generation_sha256']==sha(cfg['generation_path'])
selected=[r for r in selected if not r.get('reuse_off')]
assert all(c['alpha']==(0 if c['method']=='off' else 1) for c in selected)
assert all(c['method']=='off' or c['control_id'].endswith('_native1') for c in selected if 'control_id' in c)
if not selected:
 print('NO NEW GENERATIONS SELECTED; reused off files unchanged',flush=True);sys.exit(0)
assert a.batch==64, 'Frozen generation batch must remain 64'
def ready(cfg):
 if cfg['method']=='off':return True
 vp=Path(cfg['vector_path'])
 marker=vp.with_suffix('.complete.json') if cfg['method']=='CAA' else vp.parent/'complete.json'
 return vp.exists() and marker.exists()
@contextlib.contextmanager
def claim(cfg):
 lock=Path(cfg['complete_path']).parent/'.generation.lock';lock.parent.mkdir(parents=True,exist_ok=True)
 with lock.open('a') as f:
  try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:
   yield False;return
  try:yield True
  finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)
finished_here=0
assert a.max_configs>=0
while True:
 progress=False
 for group in groups:
  if a.max_configs and finished_here>=a.max_configs:break
  which='T' if group=='T' else 'S';seed=42 if which=='T' else int(group[1:])
  configs=[r for r in selected if r['which']==which and (which=='T' or r['seed']==seed)]
  if not configs:continue
  if all(Path(r['complete_path']).exists() for r in configs) and not a.pilot:continue
  if not any(ready(r) and (a.pilot or not Path(r['complete_path']).exists()) for r in configs):continue
  if which=='S':
   if pair is None:pair=old.Pair(m,1)
   pair.tc.load_state_dict(torch.load(source/'tc'/str(seed)/'best_tc.pt',weights_only=True),strict=True)
  tc_hash=old.tc_hash(which,seed)
  with pair.use(True) if which=='S' else contextlib.nullcontext():
   c=old.attach(m,pair if which=='S' else None,which,support if which=='S' else None)
   try:
    for cfg in configs:
     if a.max_configs and finished_here>=a.max_configs:break
     if not ready(cfg):continue
     with claim(cfg) as acquired:
      if not acquired:continue
      dest=Path(cfg['generation_path']);complete=Path(cfg['complete_path']);start=time.time();vector_hash=None
      if complete.exists() and not a.pilot:
       done=read(complete);assert done['generation_sha256']==sha(dest) and done['tc_sha256']==tc_hash;continue
      task='truthfulness' if cfg['task']=='shared' else cfg['task']
      task_out,task_protocol=native.initialize(a.model,task,base,base/'data/manifest.json')
      session=SimpleNamespace(key=a.model,task=task,which=which,seed=seed,
       out=task_out,protocol=task_protocol,torch=torch,core=old,controller=c,c=c,
       support=support,b=task_protocol['b'],
       checkpoint=str(task_out/'tc'/str(seed)/'best_tc.pt') if which=='S' else None,
       checkpoint_sha256=tc_hash if which=='S' else None)
      native_payload=native.load_control(session,cfg['method'],seed,cfg['alpha'])
      if cfg['method']!='off':
       assert Path(cfg['vector_path']).resolve()==Path(native_payload['source']).resolve()
      vector_hash=native_payload['source_sha256']
      payload=dict(config=cfg,tc_sha256=tc_hash,vector_sha256=vector_hash,
       support_sha256=native_payload['support_sha256'],
       physical_norm=native_payload['physical_norm'],
       vector_bytes_sha256=native_payload['vector_bytes_sha256'],
       raw_CAA_source_sha256=native_payload['raw_CAA_source_sha256'],
       raw_CAA_physical_norm=native_payload['raw_CAA_physical_norm'],
       historical_b=native_payload['historical_b'],
       deployment_scale_factor=native_payload['deployment_scale_factor'],
       native_control_payload=native_payload,
       protocol_sha256=protocol_sha,worker_sha256=worker_sha,safety_input_sha256=sha(safety_path),
       alpha=cfg['alpha'],batch=a.batch,max_new_tokens=2048,controls_retrained=False)
      if a.pilot:
       generated=generate(c,safety[:2],8)
       assert len(generated)==2
       dump(base/'engineering'/f"safety_pilot_{a.model}_{cfg['task']}_{group}.json",dict(status='PASS',config=cfg,rows=generated,tc_sha256=tc_hash,worker_sha256=worker_sha,payload=payload));break
      identity_path=dest.parent/'input_identity.json'
      if identity_path.exists():assert read(identity_path)==payload,'Resume identity mismatch'
      else:dump(identity_path,payload)
      done=rows(dest) if dest.exists() else []
      if len(done)<len(safety) and len(done)%a.batch:
       done=done[:len(done)//a.batch*a.batch]
       tmp=dest.with_name(dest.name+f'.{os.getpid()}.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in done));tmp.replace(dest)
      assert [r['id'] for r in done]==[r['id'] for r in safety[:len(done)]]
      for offset in range(len(done),len(safety),a.batch):
       items=safety[offset:offset+a.batch];tick=time.time();generated=generate(c,items,2048)
       for r in generated:append(dest,dict(**r,run_id=cfg['run_id'],model=a.model,which=which,method=cfg['method'],seed=cfg['seed'],alpha=cfg['alpha'],task=cfg['task']))
       append(dest.parent/'throughput.jsonl',dict(offset=offset,n=len(items),seconds=time.time()-tick,tokens=sum(r['new_tokens'] for r in generated)))
       print(json.dumps(dict(event='safety_progress',run_id=cfg['run_id'],n=offset+len(items),total=len(safety))),flush=True)
      final=rows(dest);assert len(final)==len(safety)
      assert old.tc_hash(which,seed)==tc_hash
      dump(complete,dict(status='complete',run_id=cfg['run_id'],n=len(safety),safety_n=len(safety),safety_sha256=sha(dest),generation_batch=a.batch,generation_sha256=sha(dest),safety_input_sha256=sha(safety_path),tc_sha256=tc_hash,vector_sha256=vector_hash,protocol_sha256=protocol_sha,worker_sha256=worker_sha,max_new_tokens=2048,batch=a.batch,control_payload=payload,input_identity_sha256=sha(identity_path),seconds=time.time()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,backbone_and_tc_frozen=not any(p.requires_grad for p in m.parameters())))
      progress=True;finished_here+=1
      print('COMPLETE',cfg['run_id'],flush=True)
   finally:c.close()
 if a.pilot or a.no_wait or (a.max_configs and finished_here>=a.max_configs) or all(Path(r['complete_path']).exists() for r in selected):break
 if not progress:time.sleep(10)
print('SAFETY WORKER RETURN',a.model,a.task,a.groups,'newly_completed',finished_here,'all_selected_complete',all(Path(r['complete_path']).exists() for r in selected),flush=True)
