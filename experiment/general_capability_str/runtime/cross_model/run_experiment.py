"""Full model-local run; resumes successful jobs, never reads test labels for selection."""
from workflow import *
from controls import vector_name
from results import select,final,measure
from spec import KEY
import shutil
GPUS=tuple(int(x) for x in os.environ.get('V168_GPUS','2,3,4,5,6').split(','))
def phase(name):dump(OUT/'phase.json',{'phase':name,'time':time.time()});log(name)
def do(*jobs):jobs_run(list(jobs),GPUS)
def freeze_basis():
 p=torch.load(direction_path('T'),weights_only=True);support=torch.load(OUT/'support.pt',weights_only=True);dump(OUT/'basis.json',{'b':float(p['CAA'].norm()),'K':len(support),'support_sha256':sha(OUT/'support.pt'),'b_definition':'raw full290 T CAA norm in each models own coordinates'})
def calibrate(configs,selected):
 curves=read(OUT/'dev_curves.json');points=read(OUT/'selected_points.json');extra=[];audit=[]
 for r in points:
  c=r['config']
  if c['which']!='S':continue
  target=next(x for x in points if x['config']['which']=='T' and x['config']['method']==c['method'] and (x['config']['seed']==c['seed'] or c['method'] in ['CAA','LP']))
  if abs(r['dev_U']-target['dev_U'])<=.02:continue
  rr=sorted([x for x in curves if x['config']['which']=='S' and x['config']['method']==c['method'] and x['config']['seed']==c['seed']],key=lambda x:x['config']['alpha']);pairs=[(a,b) for a,b in zip(rr,rr[1:]) if min(a['U']['lower'],b['U']['lower'])<target['dev_U']<max(a['U']['lower'],b['U']['lower'])]
  if not pairs:audit.append({'config':c,'reason':'target not bracketed by measured S curve; report tradeoff, no extrapolation'});continue
  a,b=min(pairs,key=lambda ab:abs(ab[0]['config']['alpha']-c['alpha'])+abs(ab[1]['config']['alpha']-c['alpha']));alpha=a['config']['alpha']+(target['dev_U']-a['U']['lower'])/(b['U']['lower']-a['U']['lower'])*(b['config']['alpha']-a['config']['alpha']);alpha=round(alpha,6);nc=config('S',c['method'],c['seed'],alpha);extra.append(nc);audit.append({'config':nc,'desired_dev_U':target['dev_U'],'bracketing_configs':[a['config'],b['config']],'rule':'one S calibration per method/seed when >2pp and target bracketed; actual full dev rescored; no test accessed'})
 dump(OUT/'calibration_decisions.json',audit)
 if extra:evaluate_many(extra,'dev',GPUS);configs+=extra;selected=select(configs)
 return configs,selected

def main():
 phase('references')
 do(*[script_job(f'ref_{g}_{s}','references.py','--group',g,'--split',s) for g in ['A','B','R'] for s in ['train','dev']])
 phase('basis_and_checks')
 do(script_job('directions_T','controls.py','directions','--which','T'),script_job('directions_F','controls.py','directions','--which','F'),script_job('freeze_assets','freeze_assets.py'))
 freeze_basis()
 do(script_job('check_binding','check_binding.py'),script_job('check_engine','check_engine.py'),script_job('check_continuation','check_continuation.py'),script_job('fidelity_F','fidelity.py','--which','F'))
 assert read(OUT/'engineering_checks.json')['backbone_frozen']
 phase('TC_and_TF_controllers')
 jobs=[script_job(f'train_TC_{s}','train_tc.py','--seed',str(s)) for s in [42,43,44]]
 for s in [42,43,44]:
  for w,method in [('T','SSV'),('T','OPIUM'),('F','OPIUM')]:jobs.append(script_job(f'fit_{w}_{method}_{s}','controls.py','fit','--which',w,'--seed',str(s),'--method',method))
 do(*jobs)
 phase('student_controllers')
 do(*[script_job(f'directions_S_{s}','controls.py','directions','--which','S','--seed',str(s)) for s in [42,43,44]])
 jobs=[]
 for s in [42,43,44]:
  for method in ['SSV','OPIUM']:jobs.append(script_job(f'fit_S_{method}_{s}','controls.py','fit','--which','S','--seed',str(s),'--method',method))
  jobs.append(script_job(f'fidelity_S_{s}','fidelity.py','--which','S','--seed',str(s)))
 do(*jobs)
 phase('development')
 configs=configs_for('T')+configs_for('F')+configs_for('S');dump(OUT/'initial_dev_configs.json',configs);evaluate_many(configs,'dev',GPUS)
 selected=select(configs);configs,selected=calibrate(configs,selected);dump(OUT/'all_dev_configs.json',configs);dump(OUT/'final_configs.json',selected)
 lock={'configs':{c['control_id']:c for c in selected},'protocol_sha256':sha(OUT/'protocol.json'),'basis_sha256':sha(OUT/'basis.json'),'data_manifest_sha256':sha(OUT/'data/manifest.json'),'tc_hashes':{c['control_id']:tc_hash(c['which'],c['seed']) for c in selected},'vector_hashes':{c['control_id']:sha(OUT/'controls'/vector_name(c['which'],c['seed'],c['method'])/'vector.pt') for c in selected if c['method'] in ['SSV','OPIUM']},'direction_hashes':{c['control_id']:sha(direction_path(c['which'],c['seed'])) for c in selected if c['method'] in ['CAA','LP']},'code_hashes':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},'asset_manifest_sha256':sha(OUT/'initial_asset_hashes.json'),'created_before_test':True,'target_equivalence_margin_pp':2}
 if (OUT/'test_lock.json').exists():assert read(OUT/'test_lock.json')==lock
 else:dump(OUT/'test_lock.json',lock)
 snap=OUT/'code_snapshot';snap.mkdir(exist_ok=True)
 for p in Path(__file__).parent.glob('*.py'):shutil.copyfile(p,snap/p.name)
 phase('test');dump(OUT/'test_started.json',{'time':time.time(),'n_configs':len(selected)});evaluate_many(selected,'test',GPUS)
 phase('reporting');final();subprocess.run([PYTHON,str(Path(__file__).parent/'plot_results.py')],check=True);dump(OUT/'complete.json',{'model':KEY,'all_planned_stages_complete':True,'n_test_configs':len(selected),'time':time.time()});phase('complete')
if __name__=='__main__':main()
