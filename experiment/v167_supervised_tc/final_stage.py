from workflow import *
from controls import vector_name
from results import select,final
import subprocess
wait_paths([OUT/'TF_development_complete.json',OUT/'S_development_complete.json'])
configs=read(OUT/'TF_dev_configs.json')+read(OUT/'S_dev_configs.json');selected=select(configs);dump(OUT/'final_configs.json',selected);lock={'configs':{c['control_id']:c for c in selected},'protocol_sha256':sha(OUT/'protocol.json'),'data_manifest_sha256':sha(OUT/'data/manifest.json'),'tc_hashes':{c['control_id']:tc_hash(c['which'],c['seed']) for c in selected},'vector_hashes':{c['control_id']:sha(OUT/'controls'/vector_name(c['which'],c['seed'],c['method'])/'vector.pt') for c in selected if c['method'] in ['SSV','OPIUM']},'direction_hashes':{c['control_id']:sha(direction_path(c['which'],c['seed'])) for c in selected if c['method'] in ['CAA','LP']},'implementation_notes_sha256':sha(OUT/'implementation_notes.json'),'initial_asset_manifest_sha256':sha(OUT/'initial_asset_hashes.json'),'code_hashes':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},'target_equivalence_margin_pp':2,'primary_comparison':'S-OPIUM minus T-OPIUM; 10000 paired semantic-cluster bootstrap; seeds averaged per question, separate per-seed results','created_before_test':True}
path=OUT/'test_lock.json'
if path.exists():assert read(path)==lock
else:dump(path,lock)
dump(OUT/'test_started.json',{'frozen_config_count':len(selected),'time':time.time()});evaluate_many(selected,'test',(2,3,4,5,6,7));dump(OUT/'phase.json',{'phase':'reporting'});final();subprocess.run([PYTHON,str(Path(__file__).parent/'plot_results.py')],check=True);dump(OUT/'complete.json',{'report':str(ROOT/'result_exp_V16_7_supervised_tc.md'),'all_planned_stages_complete':True,'time':time.time()})
