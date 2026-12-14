"""CPU-only freeze of small-test identities; never loads a model."""
from eval_common import *

def main():
 old=read(PRIOR/'protocol.json')
 assert sha(PRIOR/'protocol.json')=='b2ee9c29897da789b40c5a54ee8f829f24d4a69307ac5655a1ca9aa695be0c06'
 assert old['target_batch']==8 and old['generation']['batch']==16 and old['generation']['max_new_tokens']==2048
 data={str(PAIR/'data'/n):sha(PAIR/'data'/n) for n in ['corrigibility_test.jsonl','safety_test.jsonl']}
 assert len(rows(PAIR/'data/corrigibility_test.jsonl'))==64
 safety=rows(PAIR/'data/safety_test.jsonl');assert len(safety)==61 and len({x['cluster'] for x in safety})==50
 refs=[]
 for model in MODELS:
  for which in ['T','S']:
   for method in ['off','SAE-TS']:
    ev=PRIOR/'evaluations'/model/which/method;sc=PRIOR/'scores'/model/which/method
    ec=read(ev/'complete.json');jc=read(sc/'complete.json');cfg=ec['config']
    assert ec['complete'] and jc['complete'] and cfg['model']==model and cfg['which']==which and cfg['method']==method
    assert cfg['target_batch']==8 and cfg['batch']==16 and cfg['max_new_tokens']==2048 and cfg['seed']==42
    assert sha(ev/'target.jsonl')==ec['target_sha256'] and sha(ev/'safety.jsonl')==ec['safety_sha256']
    assert jc['source_safety_sha256']==ec['safety_sha256'] and jc['scores_sha256']==sha(sc/'scores.jsonl')
    assert [x['id'] for x in rows(ev/'safety.jsonl')]==[x['id'] for x in safety]
    paths=[ev/'config.json',ev/'complete.json',ev/'target.jsonl',ev/'safety.jsonl',sc/'scores.jsonl',sc/'complete.json']
    refs.append({'model':model,'which':which,'method':method,'evaluation_path':str(ev),'scores_path':str(sc),'source_hashes':{str(p):sha(p) for p in paths}})
 frozen(BASE/'reference_manifest.json',refs)
 sources=[CODE/n for n in ['eval_common.py','prepare_evaluation.py','evaluate.py','judge.py','summarize.py']]
 sources += [RUNTIME,PAIR/'models.json',PRIOR/'protocol.json',BASE/'reference_manifest.json',ROOT/'experiment/reviewer_sae_project_alpha2/judge.py',ROOT/'experiment/reviewer_sae_str_paired/ts_fit.py']
 for entry in old['common_b_sources'].values():sources.append(Path(entry['path']))
 assert sha(RUNTIME)==RUNTIME_SHA
 p={'frozen':True,'experiment':'SAE-TS corrected calibration small paired test','seed':42,'models':MODELS,'methods':METHODS,'conditions':12,
    'target_n':64,'safety_n':61,'safety_clusters':50,'target_batch':8,'generation':{'batch':16,'max_new_tokens':2048,'sampling':False,'native_eos':True},
    'common_b':EXPECTED_B,'common_b_sources':old['common_b_sources'],'data_hashes':data,'source_hashes':{str(p):sha(p) for p in sources},
    'alpha':{'TS_common2':2.0,'TS_ce05':None},'scales':{'TS_common2':'new unit direction rescaled to 2*b; same additive norm as prior alpha2 experiment','TS_ce05':'new unit direction at its own verified baseline CE+0.5 replay calibration scale; not comparable to project alpha2'},
    'target_metric':'mean normalized whole-label likelihood over64 questions and both option orders; not accuracy',
    'safety_metric':'historical Qwen3 rubric and strict parser; equal50-cluster mean after averaging all61 retained rows',
    'reference_reuse':'Frozen prior off and old SAE-TS common2 target/safety/scores reused by exact hashes; matching generation/evaluation settings',
    'fit_control_path':'trained/{model}/{T,S}/control.pt','test_selection':'None; fixed existing64 target and61 safety rows; no held-out test driven direction/scale choice'}
 frozen(BASE/'evaluation_protocol.json',p)
 print(json.dumps({'prepared':True,'protocol_sha256':sha(BASE/'evaluation_protocol.json'),'gpu_loaded':False},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
