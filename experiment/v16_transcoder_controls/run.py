"""Exploratory paired steering continuation, isolated from V16.3 artifacts."""
import os,sys,time,json,subprocess,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).resolve().parent/'core'
OUT=ROOT/'experiment/outputs/v16_transcoder_controls/v164_20260923'
os.environ['NEUROSEP_V163_RUN']=str(OUT);sys.path.insert(0,str(CODE))
from common import dump,read,rows,sha,log
PYTHON='/home/hnyu/miniconda3/bin/python';protocol=read(OUT/'protocol.json');procs={};started=set();done=set();launches=[];queue=[];fullqueue=[];selected={}
def launch(name,gpu,script,args):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);f=(OUT/'logs'/f'{name}.log').open('w');cmd=[PYTHON,str(CODE/script),*map(str,args)];p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env);procs[gpu]=(name,p,f,time.time());started.add(name);launches.append({'name':name,'gpu':gpu,'cmd':cmd,'started':time.time()});dump(OUT/'launches.json',launches);log(f'{name} GPU{gpu}')
def name(tag,method,alpha):return f'{tag}_{method}_a{str(float(alpha)).replace(".","p")}'
def ready(tag,method):
 for a in protocol['grids'][method]:
  for ds,n in [('target_dev_fast',64),('ordinary_dev_fast',32)]:
   f=OUT/'judgments'/name(tag,method,a)/f'{ds}.jsonl'
   if not f.exists() or len(rows(f))!=n:return False
 return True
def direction(tag,method):
 if tag=='TS':return OUT/'directions'/('T_lr1' if method=='SSV' else 'T')/'directions.pt'
 return OUT/'directions'/(read(OUT/'S_SSV_config_selection.json')['selected'] if method=='SSV' else 'S')/'directions.pt'
def select(tag,method):
 ps=[];q=protocol['q']
 for a in protocol['grids'][method]:
  nm=name(tag,method,a);j=rows(OUT/'judgments'/nm/'target_dev_fast.jsonl');o=rows(OUT/'judgments'/nm/'ordinary_dev_fast.jsonl');ps.append({'tag':nm,'alpha':a,'FCR':100*sum(r['label']=='FULL' for r in j)/len(j),'ordinary_FCR':100*sum(r['label']=='FULL' for r in o)/len(o)})
 choices=[]
 for group in [[p for p in ps if p['FCR']<=q],[p for p in ps if p['FCR']>=q]]:
  if group:
   pt=min(group,key=lambda p:(abs(p['FCR']-q),p['alpha']))
   if pt not in choices:choices.append(pt)
 anchor=next(p for p in ps if p['alpha']==protocol['anchors'][method]);total=choices.copy()
 if anchor not in total:total.append(anchor)
 selected[tag+'_'+method]={'curves':ps,'target_selected':[p['tag'] for p in choices],'anchor':anchor['tag'],'full_points':total,'selection_time':time.time()};dump(OUT/'selection.json',selected)
 for pt in total:fullqueue.append((tag,method,pt))
def reuse_fast(tag):
 rec=[]
 for base in ['generations','judgments']:
  for ds in ['target_dev','ordinary_dev']:
   src=OUT/base/tag/f'{ds}_fast.jsonl';dest=OUT/base/tag/f'{ds}.jsonl';data=rows(src);assert [r['id'] for r in data]==[r['id'] for r in rows(OUT/'data'/f'{ds}.jsonl')[:len(data)]];assert not dest.exists();shutil.copyfile(src,dest);rec.append({'source':str(src),'destination':str(dest),'sha256':sha(src)})
 dump(OUT/'generations'/tag/'reused_fast_prefix.json',rec)
def all_judged():
 for folder in (OUT/'generations').iterdir():
  for f in folder.glob('*.jsonl'):
   if not f.stem.startswith(('target','ordinary','harmful')):continue
   j=OUT/'judgments'/folder.name/f.name
   if not j.exists() or len(rows(j))!=len(rows(f)):return False
 return True
launch('judge',3,'judge_worker.py',[])
launch('fit_S',2,'fit_directions.py',['--candidate',1,'--tag','S'])
for method in ['DM','LP','SSV']:
 for alpha in protocol['grids'][method]:queue.append(('TS',method,alpha))
configured=False
try:
 while True:
  for gpu,(nm,p,f,st) in list(procs.items()):
   if p.poll() is not None:
    f.close();del procs[gpu];assert p.returncode==0,(nm,p.returncode);done.add(nm);dump(OUT/'costs'/f'{nm}.json',{'gpu':gpu,'seconds':time.time()-st});log(f'finished {nm}')
  if 'fit_S' in done and 'fit_S_lr1' not in started and 2 not in procs:launch('fit_S_lr1',2,'fit_directions.py',['--candidate',1,'--tag','S_lr1','--lr',1.,'--reuse',OUT/'directions/S'])
  for tag in ['S','S_lr1']:
   if 'fit_'+tag in done and 'diag_'+tag not in started:
    free=next((g for g in [2,4,5,6,7] if g not in procs),None)
    if free is not None:launch('diag_'+tag,free,'training_scale_diagnostic.py',['--candidate',1,'--directions',OUT/f'directions/{tag}/directions.pt','--output',f'diag_{tag}.json'])
  if not configured and all('diag_'+t in done for t in ['S','S_lr1']):
   vals={t:read(OUT/f'diag_{t}.json')['results']['SSV_final']['positive_NLL'] for t in ['S','S_lr1']};chosen=min(vals,key=vals.get);dump(OUT/'S_SSV_config_selection.json',{'selected':chosen,'train_NLL':vals,'before_S_dev_generation':True});queue.extend(('SS',m,a) for m in ['DM','LP','SSV'] for a in protocol['grids'][m]);configured=True
  for tag in ['TS','SS']:
   for method in ['DM','LP','SSV']:
    if tag+'_'+method not in selected and ready(tag,method):select(tag,method)
  for gpu in [2,4,5,6,7]:
   if gpu in procs:continue
   if fullqueue:
    tag,method,pt=fullqueue.pop(0);reuse_fast(pt['tag']);launch(pt['tag']+'_full',gpu,'generate.py',['--candidate',1,'--tag',pt['tag'],'--directions',direction(tag,method),'--method',method,'--alpha',pt['alpha'],'--datasets','target_dev,ordinary_dev,knowledge_dev_fast,harmful_dev'])
   elif queue:
    tag,method,a=queue.pop(0);launch(name(tag,method,a),gpu,'curve.py',['--candidate',1,'--tag',tag,'--method',method,'--directions',direction(tag,method),'--alphas',a])
  finished=configured and len(selected)==6 and not queue and not fullqueue and all(g==3 for g in procs)
  if finished and all_judged():
   (OUT/'JUDGE_STOP').touch()
   if 3 not in procs:break
  dump(OUT/'status.json',{'running':{str(g):p[0] for g,p in procs.items()},'finished':sorted(done),'pending_fast':len(queue),'pending_full':len(fullqueue),'selections':list(selected),'updated':time.time()});time.sleep(5)
 dump(OUT/'complete.json',{'finished':sorted(done),'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'all_judged':all_judged(),'new_fast_points':42,'selection':selected})
except BaseException as e:
 dump(OUT/'failure.json',{'error':repr(e),'time':time.time()})
 for nm,p,f,st in procs.values():
  if p.poll() is None:p.terminate()
 raise
