"""Generate all frozen alpha3/4 configurations, then judge four stable shards."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[4]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'experiment/outputs/reviewer2_qwen_strength34_20261111/qwen3_14b'
os.environ['NEUROSEP_QWEN_OUT']=str(OUT)
sys.path.insert(0,str(ROOT/'experiment/reviewer2_qwen/models/qwen3_14b'))
from run_experiment import run_jobs,phase
from core import read,dump,sha,PYTHON,time
if __name__=='__main__':
 assert read(OUT/'prepare_complete.json')['test_lock_sha256']==sha(OUT/'test_lock.json')
 for path,digest in read(OUT/'legacy_library_hashes.json').items():assert sha(Path(path))==digest
 configs=read(OUT/'final_configs.json');assert len(configs)==32
 jobs=[];phase('test')
 for cfg in configs:
  path=OUT/'configs'/(cfg['control_id']+'.json');dump(path,cfg)
  jobs.append({'name':'eval_'+cfg['control_id'],'argv':[PYTHON,str(CODE/'worker.py'),'--config',str(path),'--split','test'],'expected':[str(OUT/'evaluations/test'/cfg['control_id']/'complete.json'),str(OUT/'evaluations/test'/cfg['control_id']/'actual_control.json')]})
 run_jobs(jobs,[4,5,6,7]);dump(OUT/'generation_complete.json',{'model':'qwen3_14b','n_configs':32,'time':time.time()})
 phase('scoring');jobs=[]
 for shard in range(4):
  selected=configs[shard::4];path=OUT/'score_manifests'/f'test_{shard}.json';dump(path,{'configs':selected,'split':'test'})
  jobs.append({'name':f'score_test_{shard}','argv':[PYTHON,str(CODE/'judge.py'),'--manifest',str(path)],'expected':[str(OUT/'scores/test'/(c['control_id']+'.complete.json')) for c in selected]})
 run_jobs(jobs,[4,5,6,7]);dump(OUT/'complete.json',{'model':'qwen3_14b','n_configs':32,'alphas':[3,4],'all_planned_stages_complete':True,'time':time.time()});phase('complete')
