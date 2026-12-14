from shared import *
import subprocess,signal,sys,argparse
CODE=Path(__file__).parent

def available():
 gs=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
 ps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 busy={s.split(',')[0].strip() for s in ps.splitlines() if s.strip()}
 return [int(a[0]) for line in gs.splitlines() if (a:=[x.strip() for x in line.split(',')]) and int(a[0]) in range(8) and a[1] not in busy and int(a[2])<1024]
def jobs(pilot=False):
 result=[]
 for key,m in read(BASE/'models.json').items():
  cfgs=[c for c in m['configs'] if (not pilot or (c['which']=='T' and c['method']=='CAA') or (c['which']=='S' and c['seed']==42 and c['method']=='SSV'))]
  for c in cfgs:
   argv=[PYTHON,str(CODE/'eval_mmlu.py'),'--model',key,'--config',c['control_id']]+(['--pilot'] if pilot else [])
   result.append({'id':('pilot_' if pilot else 'eval_')+key+'_'+c['control_id'],'model':key,'config':c,'argv':argv})
 if not pilot:
  durations={k:max(read(f)['benchmark_seconds'] for f in (BASE/'pilots'/k).glob('*.json')) for k in read(BASE/'models.json')}
  batches=[]
  for key in read(BASE/'models.json'):
   selected=[r for r in result if r['model']==key]
   for i in range(4):
    chunk=selected[i::4];tag=f'batch_{i}';manifest=BASE/'batches'/key/(tag+'.json');dump(manifest,[r['config']['control_id'] for r in chunk])
    batches.append({'id':'eval_'+key+'_'+tag,'model':key,'config':{'control_id':tag},'argv':[PYTHON,str(CODE/'eval_mmlu.py'),'--model',key,'--config-list',str(manifest)]})
  result=sorted(batches,key=lambda r:-durations[r['model']])
 return result

def schedule(todo,stage):
 pending=[];active={};(BASE/'logs').mkdir(exist_ok=True)
 for j in todo:
  p=BASE/'jobs'/(j['id']+'.json')
  if p.exists() and read(p).get('returncode')==0:
   assert read(p)['argv']==j['argv'];continue
  pending.append(j)
 try:
  while pending or active:
   if (BASE/'STOP_REQUESTED.json').exists():raise RuntimeError('user stop request')
   for gpu in available():
    if gpu in active or not pending:continue
    j=pending.pop(0);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
    f=(BASE/'logs'/(j['id']+'.log')).open('a');p=subprocess.Popen(j['argv'],env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    r={**j,'gpu':gpu,'pid':p.pid,'started':time.time(),'state':'running'};dump(BASE/'jobs'/(j['id']+'.json'),r);active[gpu]=(p,f,r);log('start GPU'+str(gpu)+' '+j['id'])
   for gpu,(p,f,r) in list(active.items()):
    rc=p.poll()
    if rc is None:continue
    f.close();r.update(returncode=rc,seconds=time.time()-r['started'],state='complete' if rc==0 else 'failed');dump(BASE/'jobs'/(r['id']+'.json'),r);del active[gpu];log('exit '+str(rc)+' '+r['id'])
    if rc:raise RuntimeError('Failed '+r['id'])
   dump(BASE/'queue_status.json',{'stage':stage,'pending':len(pending),'active':{str(g):{'id':r['id'],'pid':p.pid,'model':r['model'],'config':r['config']['control_id']} for g,(p,f,r) in active.items()},'time':time.time()})
   if pending or active:time.sleep(5)
 except BaseException:
  for p,f,r in active.values():
   if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   f.close()
  raise

def freeze():
 pilots=[read(f) for f in (BASE/'pilots').glob('*/*.json')];assert len(pilots)==6 and all(p['pass'] for p in pilots)
 files=[BASE/'protocol.json',BASE/'models.json',BASE/'data/manifest.json',BASE/'data/test.jsonl',BASE/'data/dev_examples.jsonl',*[CODE/n for n in ['shared.py','prepare.py','eval_mmlu.py','run.py']]]
 value={'files':{str(p.relative_to(ROOT)):sha(p) for p in files},'scope':'72 configurations, 1140 questions each; user-confirmed 10 conditions per model','pilot_hashes':{str(p.relative_to(ROOT)):sha(p) for p in (BASE/'pilots').glob('*/*.json')}}
 if (BASE/'lock.json').exists():assert read(BASE/'lock.json')==value
 else:dump(BASE/'lock.json',value)

def main():
 p=argparse.ArgumentParser();p.add_argument('--pilots-only',action='store_true');args=p.parse_args()
 schedule(jobs(True),'pilots')
 if args.pilots_only:return
 freeze();schedule(jobs(False),'evaluation');dump(BASE/'queue_status.json',{'stage':'reporting','pending':0,'active':{},'time':time.time()})
 subprocess.run([PYTHON,str(CODE/'report.py')],cwd=ROOT,check=True)
 dump(BASE/'complete.json',{'time':time.time(),'all_complete':True,'test_n':1140,'configs':72});log('COMPLETE')
if __name__=='__main__':main()
