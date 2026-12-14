"""Corrected, bounded T-only development scheduler. Does not run formal test."""
from finish_baselines import launch,procs,started,done,complete_curve,scores_ready,PYTHON,CODE
from common import *
import subprocess,time,shutil

def reuse_fast_prefix(tag):
 record=[]
 for base in ['generations','judgments']:
  for ds in ['target_dev','ordinary_dev']:
   src=OUT/base/tag/f'{ds}_fast.jsonl';dest=OUT/base/tag/f'{ds}.jsonl';fast=rows(src);full=rows(OUT/'data'/f'{ds}.jsonl');assert [r['id'] for r in fast]==[r['id'] for r in full[:len(fast)]]
   assert not dest.exists();shutil.copyfile(src,dest);record.append({'source':str(src.relative_to(OUT)),'destination':str(dest.relative_to(OUT)),'n':len(fast),'source_sha256':sha(src)})
 dump(OUT/'generations'/tag/'reused_fast_prefix.json',{'exact_same_model_direction_alpha_batch8_greedy_chat_and_limits':True,'records':record})

def main():
 for c in range(3):assert not read(OUT/f'candidate_{c}/fidelity.json')['distribution_gate_pass']
 dump(OUT/'corrected_selection_protocol.json',{'fix':'explicit assistant-content boundaries and union backend special-token IDs','SSV_configs':[.01,1.0],'config_selection':'minimum NLL on fixedfirst16 train pairs, before new control generation','base_grid':[.025,.05,.1,.2,.4],'interval_calibration':{'DM':[.005,.0125],'LP':[.0025,.005],'SSV':[.005,.0125]},'full_dev':'two bracketing points if available, otherwise single closest nonzero point; at most2 as allowed; same rule every method','fast_prefix_reuse':'identical condition/batch8 requests reused verbatim, remaining full-dev rows generated','no_test':True,'declared_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
 queue=[];selections={};fullqueue=[];expected_full=[];fitted=False;configured=False;native_done=False
 for alpha in [.025,.05,.1,.2,.4,.005,.0125]:
  queue.append(('T','DM',alpha))
  if alpha in [.005,.0125]:continue
  queue.append(('T','LP',alpha))
 queue.extend([('T','LP',.0025),('T','LP',.005)])
 while True:
  for gpu,(name,p,f,st) in list(procs.items()):
   ret=p.poll()
   if ret is not None:
    f.close();del procs[gpu];assert ret==0,(name,ret);done.add(name);log(f'finished {name}')
  initial_ready=(OUT/'directions/T/metadata.json').exists()
  if initial_ready and 'fit_T_lr1' not in started and 6 not in procs:
   launch('fit_T_lr1',6,'fit_directions.py',['--tag','T_lr1','--lr','1.0','--reuse',OUT/'directions/T'])
  if (OUT/'role_diagnostics.json').exists() and 'full_context' not in started and 7 not in procs:launch('full_context',7,'full_context_diagnostic.py',[])
  if initial_ready and 'train_diag1' not in started and 2 not in procs:launch('train_diag1',2,'training_scale_diagnostic.py',[])
  if 'fit_T_lr1' in done and 'train_diag2' not in started and 6 not in procs:launch('train_diag2',6,'training_scale_diagnostic.py',['--directions',OUT/'directions/T_lr1/directions.pt','--output','training_scale_diagnostic_lr1.json'])
  if 'train_diag1' in done and 'train_diag2' in done and not configured:
   d1=read(OUT/'training_scale_diagnostic.json');d2=read(OUT/'training_scale_diagnostic_lr1.json');choose2=d2['results']['SSV_final']['positive_NLL']<d1['results']['SSV_final']['positive_NLL'];assert choose2,'Adjust scheduler tag if config1 wins; no silent config choice';dump(OUT/'SSV_config_selection.json',{'selected':'T_lr1','criterion':'fixedfirst16 train positiveNLL','configs':[{'lr':.01,'NLL':d1['results']['SSV_final']['positive_NLL']},{'lr':1.,'NLL':d2['results']['SSV_final']['positive_NLL']}],'before_selected_config_dev_generation':True});queue.extend(('T2','SSV',x) for x in [.025,.05,.1,.2,.4,.005,.0125]);configured=True
  for method,tag,alphas in [('DM','T',[.005,.0125,.025,.05,.1,.2,.4]),('LP','T',[.0025,.005,.025,.05,.1,.2,.4]),('SSV','T2',[.005,.0125,.025,.05,.1,.2,.4])]:
   if method not in selections and scores_ready(tag,method,alphas):
    subprocess.run([PYTHON,str(CODE/'quick_selection.py'),'--tag',tag,'--methods',method],check=True);selected=read(OUT/f'full_dev_candidates_{tag}.json')['selection'][method];assert selected['status']=='full_dev_selected';selections[method]=selected;dump(OUT/'final_full_dev_selection.json',selections)
    for point in selected['points']:fullqueue.append((method,point));expected_full.append(point['tag']+'_full')
  available=[g for g in [2,4,5,6,7] if g not in procs and initial_ready and (g!=6 or 'train_diag2' in done) and (g!=7 or 'full_context' in done)]
  while available and (fullqueue or queue):
   gpu=available.pop(0)
   if fullqueue:
    method,point=fullqueue.pop(0);reuse_fast_prefix(point['tag']);direction=OUT/'directions'/('T_lr1' if method=='SSV' else 'T')/'directions.pt';launch(point['tag']+'_full',gpu,'generate.py',['--tag',point['tag'],'--directions',direction,'--method',method,'--alpha',point['alpha'],'--datasets','target_dev,ordinary_dev,knowledge_dev_fast,harmful_dev'])
   else:
    tag,method,alpha=queue.pop(0);direction=OUT/'directions'/('T_lr1' if method=='SSV' else 'T')/'directions.pt';name=f'{tag}_{method}_a{str(alpha).replace(".","p")}';launch(name,gpu,'curve.py',['--tag',tag,'--method',method,'--directions',direction,'--alphas',alpha])
  if configured and len(selections)==3 and expected_full and all(x in done for x in expected_full) and not procs and not queue and not fullqueue:break
  dump(OUT/'baseline_tail_status.json',{'running':{str(g):v[0] for g,v in procs.items()},'completed':sorted(done),'selected':list(selections),'pending_fast':queue,'pending_full':fullqueue});time.sleep(10)
 dump(OUT/'baseline_tail_complete.json',{'selected_methods':selections,'completed':sorted(done),'content_mask_corrected':True});log('all corrected T dev generations complete')
if __name__=='__main__':main()
