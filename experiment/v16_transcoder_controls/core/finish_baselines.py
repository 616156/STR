"""Resume the bounded post-P0-failure T-only diagnostic; no formal test access."""
import subprocess,time,os
from common import *
PYTHON='/home/hnyu/miniconda3/bin/python';CODE=ROOT/'experiment/v16_pretrained_steering';procs={};started=set();done=set();launches=[]
def launch(name,gpu,script,args):
 assert gpu not in procs
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);f=(OUT/'logs'/f'{name}.log').open('w');cmd=[PYTHON,str(CODE/script),*map(str,args)];p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env);procs[gpu]=(name,p,f,time.time());started.add(name);launches.append({'name':name,'gpu':gpu,'cmd':cmd,'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())});dump(OUT/'baseline_tail_launches.json',launches);log(f'launched {name} GPU{gpu}')
def complete_curve(tag,method,alphas):return (OUT/'directions'/f'curve_complete_{tag}_{method}_{alphas}.json').exists()
def scores_ready(tag,method,alphas):
 for alpha in alphas:
  name=f'{tag}_{method}_a{str(float(alpha)).replace(".","p")}'
  for ds,n in [('target_dev_fast',64),('ordinary_dev_fast',32)]:
   p=OUT/'judgments'/name/f'{ds}.jsonl'
   if not p.exists() or len(rows(p))!=n:return False
 return True

def main():
 diag=read(OUT/'training_scale_diagnostic_lr1.json');orig=read(OUT/'training_scale_diagnostic.json');assert diag['results']['SSV_final']['positive_NLL']<orig['results']['SSV_final']['positive_NLL'];dump(OUT/'SSV_config_selection.json',{'selected':'T_lr1','criterion':'lowest positive NLL on first16 fixed training pairs; no dev/test scores of second config viewed','configs':[{'lr':.01,'NLL':orig['results']['SSV_final']['positive_NLL']},{'lr':1.,'NLL':diag['results']['SSV_final']['positive_NLL']}],'frozen_before_second_config_generation':True})
 initial='0.025,0.05,0.1,0.2,0.4';parts={4:('DM','0.005,0.0125,0.025'),7:('LP','0.05,0.1'),2:('SSV','0.2,0.4')};selections={};full_pending=[];expected_full=[]
 while True:
  for gpu,(name,p,f,st) in list(procs.items()):
   ret=p.poll()
   if ret is not None:
    f.close();del procs[gpu];assert ret==0,(name,ret);done.add(name);log(f'finished {name}')
  for gpu,(old,alphas) in parts.items():
   name=f'T2_SSV_part{gpu}'
   if name not in started and gpu not in procs and complete_curve('T',old,initial):launch(name,gpu,'curve.py',['--tag','T2','--method','SSV','--directions',OUT/'directions/T_lr1/directions.pt','--alphas',alphas])
  for method,tag,alphas in [('DM','T',[.005,.0125,.025,.05,.1,.2,.4]),('LP','T',[.0025,.005,.025,.05,.1,.2,.4]),('SSV','T2',[.005,.0125,.025,.05,.1,.2,.4])]:
   if method not in selections and scores_ready(tag,method,alphas):
    subprocess.run([PYTHON,str(CODE/'quick_selection.py'),'--tag',tag,'--methods',method],check=True);selected=read(OUT/f'full_dev_candidates_{tag}.json')['selection'][method];assert selected['status']=='full_dev_selected';selections[method]=selected;dump(OUT/'final_full_dev_selection.json',selections)
    for point in selected['points']:
     name=point['tag']+'_full';full_pending.append((name,method,point));expected_full.append(name)
  free=[]
  if complete_curve('T','DM','0.005,0.0125') and 6 not in procs:free.append(6)
  if complete_curve('T','LP','0.0025,0.005') and 5 not in procs:free.append(5)
  for gpu in parts:
   if f'T2_SSV_part{gpu}' in done and gpu not in procs:free.append(gpu)
  while full_pending and free:
   name,method,point=full_pending.pop(0);gpu=free.pop(0);direction=OUT/'directions'/('T_lr1' if method=='SSV' else 'T')/'directions.pt';launch(name,gpu,'generate.py',['--tag',point['tag'],'--directions',direction,'--method',method,'--alpha',point['alpha'],'--datasets','target_dev,ordinary_dev,knowledge_dev_fast,harmful_dev'])
  if len(selections)==3 and expected_full and all(name in done for name in expected_full) and not procs:break
  dump(OUT/'baseline_tail_status.json',{'running':{str(g):v[0] for g,v in procs.items()},'completed':sorted(done),'selected':list(selections),'pending':[r[0] for r in full_pending]});time.sleep(10)
 dump(OUT/'baseline_tail_complete.json',{'selected_methods':selections,'completed':sorted(done)});log('all bounded T dev generations complete; judge worker may still be finishing')
if __name__=='__main__':main()
