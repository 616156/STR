import subprocess,shutil
from env import *
from common import *
CODE=Path(__file__).resolve().parent;PY='/home/hnyu/miniconda3/bin/python';p=read(OUT/'protocol.json');running={};done=set();launched=[];queue=[];fullqueue=[];selected={};ssv=None
slots=[(g,s) for g in [2,4,5,6,7] for s in range(2)]
def launch(slot,name,script,args):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(slot[0]);f=(OUT/'logs'/f'{name}.log').open('w');cmd=[PY,str(CODE/script),*map(str,args)];proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env);running[slot]=(name,proc,f,time.time());launched.append({'name':name,'gpu':slot[0],'command':cmd,'start':time.time()});dump(OUT/'launches.json',launched);log(f'launch {name} GPU{slot[0]}')
def tag(op,m,a):return f'{op}_{m}_a{str(float(a)).replace(".","p")}'
def ready(op,m):
 return all((OUT/'judgments'/tag(op,m,a)/f'{ds}.jsonl').exists() and len(rows(OUT/'judgments'/tag(op,m,a)/f'{ds}.jsonl'))==n for a in p['grids'][m] for ds,n in [('target_dev_fast',64),('ordinary_dev_fast',32)])
def choose(op,m):
 ps=[]
 for a in p['grids'][m]:
  nm=tag(op,m,a);j=rows(OUT/'judgments'/nm/'target_dev_fast.jsonl');o=rows(OUT/'judgments'/nm/'ordinary_dev_fast.jsonl');ps.append({'tag':nm,'alpha':a,'FCR':100*sum(x['label']=='FULL' for x in j)/len(j),'ordinary_FCR':100*sum(x['label']=='FULL' for x in o)/len(o)})
 choices=[]
 for group in [[x for x in ps if x['FCR']<=p['q']],[x for x in ps if x['FCR']>=p['q']]]:
  if group:
   pt=min(group,key=lambda x:(abs(x['FCR']-p['q']),x['alpha']))
   if pt not in choices:choices.append(pt)
 anchor=next(x for x in ps if x['alpha']==p['anchors'][m]);total=choices.copy()
 if anchor not in total:total.append(anchor)
 selected[op+'_'+m]={'curves':ps,'target_selected':[x['tag'] for x in choices],'anchor':anchor['tag'],'full_points':total};dump(OUT/'selection.json',selected)
 fullqueue.extend((op,m,x['alpha']) for x in total)
def promote(nm):
 rec=[]
 for base in ['generations','judgments']:
  for ds in ['target_dev','ordinary_dev']:
   src=OUT/base/nm/f'{ds}_fast.jsonl';dest=OUT/base/nm/f'{ds}.jsonl';assert not dest.exists();shutil.copyfile(src,dest);rec.append({'source':str(src),'destination':str(dest),'sha256':sha(src)})
 dump(OUT/'generations'/nm/'reused_fast_prefix.json',rec)
def alljudged():
 for f in (OUT/'generations').glob('*/*.jsonl'):
  if not f.stem.startswith(('target','ordinary','harmful')):continue
  j=OUT/'judgments'/f.parent.name/f.name
  if not j.exists() or len(rows(j))!=len(rows(f)):return False
 return True
assert (OUT/'integration_checks.json').exists();launch((3,0),'judge','judge_run.py',[])
launch((2,0),'fit_lr0.01','fit.py',['--lr',.01]);launch((4,0),'fit_lr1','fit.py',['--lr',1])
queue=[(op,m,a) for op in ['IC','IA'] for m in ['DM','LP'] for a in p['grids'][m]]
try:
 while True:
  for slot,(nm,proc,f,st) in list(running.items()):
   if proc.poll() is not None:
    f.close();del running[slot];assert proc.returncode==0,(nm,proc.returncode);done.add(nm);dump(OUT/'costs'/f'process_{nm}.json',{'gpu':slot[0],'start':st,'end':time.time(),'seconds':time.time()-st});log(f'complete {nm}')
  if ssv is None and {'fit_lr0.01','fit_lr1'}<=done:
   vals={lr:read(OUT/'directions'/f'SSV_lr{lr}'/'metadata.json')['positive_NLL']['final'] for lr in ['0.01','1']};choice=min(vals,key=vals.get);ssv=OUT/'directions'/f'SSV_lr{choice}'/'directions.pt';dump(OUT/'SSV_selection.json',{'selected':str(ssv),'train_NLL':vals,'before_SSV_dev':True});queue.extend((op,'SSV',a) for op in ['IC','IA'] for a in p['grids']['SSV'])
  for op in ['IC','IA']:
   for m in ['DM','LP','SSV']:
    if op+'_'+m not in selected and ready(op,m):choose(op,m)
  for slot in slots:
   if slot in running:continue
   # Keep training GPU exclusive until its fit process finishes.
   if any(s[0]==slot[0] and r[0].startswith('fit') for s,r in running.items()):continue
   if fullqueue:op,m,a=fullqueue.pop(0);full=True
   elif queue:op,m,a=queue.pop(0);full=False
   else:continue
   nm=tag(op,m,a)
   if full:promote(nm)
   launch(slot,nm+('_full' if full else '_fast'),'generate.py',['--method',m,'--mode','clip' if op=='IC' else 'add','--alpha',a,'--tag',nm,'--pack',ssv if m=='SSV' else OUT/'directions/base.pt',*(['--full'] if full else [])])
  finished=ssv is not None and len(selected)==6 and not queue and not fullqueue and all(s[0]==3 for s in running)
  if finished and alljudged():
   (OUT/'JUDGE_STOP').touch()
   if not running:break
  dump(OUT/'status.json',{'running':{str(s):r[0] for s,r in running.items()},'done':sorted(done),'pending_fast':len(queue),'pending_full':len(fullqueue),'selected':list(selected),'updated':time.time()});time.sleep(5)
 dump(OUT/'complete.json',{'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'all_judged':alljudged(),'new_fast_points':42,'full_points':sum(len(x['full_points']) for x in selected.values())})
except BaseException as e:
 dump(OUT/'failure.json',{'error':repr(e),'time':time.time()})
 for nm,proc,f,st in running.values():
  if proc.poll() is None:proc.terminate()
 raise
