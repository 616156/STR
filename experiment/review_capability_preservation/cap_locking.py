"""Cross-process output ownership, including observation of pre-lock legacy workers."""
from cap_common import *
import contextlib,fcntl,argparse

def config_scope(args,base=BASE):
 source=read(base/'matched_manifest.json')['configs'] if args.phase=='matched' else read(base/'protocol.json')['fixed_configs']
 selected=[c for c in source if c['model']==args.model and c['which']==args.which and (args.which=='T' or c['seed']==args.seed) and (args.phase in ['all','matched'] or (c['method']=='off' if args.phase=='off' else c['method']!='off' and c['alpha'] in {'a2':[2],'high':[4,8],'a1':[1]}[args.phase]))]
 if getattr(args,'config',None):selected=[c for c in selected if c['control_id']==args.config]
 return sorted(str(base/'per_example'/b/c['model']/c['control_id']) for b in args.benchmarks.split(',') for c in selected)

def parse_worker(argv):
 script=str(CODE/'runner.py')
 if len(argv)<2 or Path(argv[1]).name!='runner.py' or str(Path(argv[1]).resolve())!=script:return None
 p=argparse.ArgumentParser(add_help=False)
 p.add_argument('--model',required=True);p.add_argument('--which',required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--phase',default='all');p.add_argument('--benchmarks',default='mmlu,gsm8k,ifeval');p.add_argument('--config');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--token-budget',type=int,default=24576);p.add_argument('--smoke-only',action='store_true')
 try:a,unknown=p.parse_known_args(argv[2:])
 except SystemExit:return None
 if unknown:raise ValueError('Unknown active worker arguments: '+repr(argv))
 return a

def process_record(pid,proc_root=Path('/proc')):
 p=proc_root/str(pid)
 try:
  raw=(p/'cmdline').read_bytes();argv=[v.decode(errors='replace') for v in raw.split(b'\0') if v];stat=(p/'stat').read_text(errors='replace');fields=stat[stat.rfind(')')+2:].split();ticks=int(fields[19]);env={}
  for item in (p/'environ').read_bytes().split(b'\0'):
   if b'=' in item:
    k,v=item.split(b'=',1)
    if k==b'CUDA_VISIBLE_DEVICES':env[k.decode()]=v.decode()
  return {'pid':int(pid),'start_ticks':ticks,'argv':argv,'gpu':env.get('CUDA_VISIBLE_DEVICES'),'state':fields[0]}
 except (FileNotFoundError,ProcessLookupError,PermissionError):return None

def worker_records(proc_root=Path('/proc')):
 records=[]
 for p in proc_root.iterdir():
  if not p.name.isdigit():continue
  r=process_record(p.name,proc_root)
  if not r or r['state']=='Z':continue
  a=parse_worker(r['argv'])
  if a is None:continue
  if r['gpu'] not in [str(i) for i in range(8)]:raise ValueError('Recognized worker has non-single GPU binding: '+repr(r))
  r.update(arguments=vars(a),scope=[] if a.smoke_only else config_scope(a));records.append(r)
 return records

def verified_alive(record,proc_root=Path('/proc')):
 current=process_record(record['pid'],proc_root)
 return current is not None and current['state']!='Z' and all(current[k]==record[k] for k in ['start_ticks','argv','gpu'])

def try_locks(scopes,root=BASE/'output_locks'):
 root.mkdir(parents=True,exist_ok=True);held=[]
 for scope in sorted(scopes):
  f=(root/(hashlib.sha256(scope.encode()).hexdigest()+'.lock')).open('a+')
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:
   f.close()
   for old in held:old.close()
   return None
  held.append(f)
 return held

@contextlib.contextmanager
def claim_outputs(args):
 scope=[] if args.smoke_only else config_scope(args);own=process_record(os.getpid());assert own is not None;priority=(own['start_ticks'],own['pid']);state=BASE/'worker_claims'/f"{own['pid']}_{own['start_ticks']}.json";began=time.time();last=0
 try:
  while True:
   blocking=[r for r in worker_records() if r['pid']!=own['pid'] and (r['start_ticks'],r['pid'])<priority and set(scope).intersection(r['scope']) and verified_alive(r)]
   held=None if blocking else try_locks(scope)
   if held is not None:break
   if time.time()-last>30:
    dump(state,{'state':'waiting_for_existing_writer','process':own,'scope':scope,'blocking_processes':blocking,'time':time.time()});log({'waiting_for_output_ownership':len(scope),'older_writer_pids':[r['pid'] for r in blocking]});last=time.time()
   time.sleep(5)
  dump(state,{'state':'claimed','process':own,'scope':scope,'time':time.time(),'wait_seconds':time.time()-began})
  try:yield
  finally:
   for f in held:f.close()
   dump(state,{'state':'released','process':own,'scope':scope,'time':time.time()})
 except BaseException as error:
  dump(state,{'state':'exited_with_error','process':own,'scope':scope,'time':time.time(),'error':type(error).__name__+': '+str(error)});raise
