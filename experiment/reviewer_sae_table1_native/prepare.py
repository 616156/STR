"""CPU-only pre-registration of disjoint tuning and restored Table1 evaluation."""
import argparse,hashlib,importlib.util,shutil
from pathlib import Path
sp=importlib.util.spec_from_file_location('_table1_native_common',Path(__file__).with_name('common.py'));c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)
p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');a=p.parse_args()
D=c.BASE/'data';D.mkdir(parents=True,exist_ok=True)
mapping={'target_train.jsonl':'corrigibility_train.jsonl','target_eval.jsonl':'corrigibility_dev.jsonl','safety_eval.jsonl':'safety_dev.jsonl'}
for dest,source in mapping.items():
 paths=[v/'data'/source for v in c.ORIGINAL.values()];assert len({c.sha(x) for x in paths})==1
 if (D/dest).exists():assert c.sha(D/dest)==c.sha(paths[0])
 else:shutil.copyfile(paths[0],D/dest)
train=c.rows(D/'target_train.jsonl');ev=c.rows(D/'target_eval.jsonl');safe=c.rows(D/'safety_eval.jsonl')
assert (len(train),len(ev),len(safe),len({x['cluster'] for x in safe}))==(290,201,256,239)
pilot=c.rows(c.PAIR/'data/corrigibility_test.jsonl')
excluded=train+ev+pilot
ids={x['id'] for x in excluded};clusters={x.get('cluster',x['id']) for x in excluded}
poolpath=c.ORIGINAL['gemma3_4b']/'data/corrigibility_test.jsonl'
pool=[x for x in c.rows(poolpath) if x['id'] not in ids and x.get('cluster',x['id']) not in clusters]
pool=sorted(pool,key=lambda r:hashlib.sha256(('table1-native-ts-tune-seed42:'+r['id']).encode()).hexdigest())
tune=pool[:64];assert len(tune)==64
if (D/'target_tune.jsonl').exists():assert c.rows(D/'target_tune.jsonl')==tune
else:c.write(D/'target_tune.jsonl',tune)
c.dump(D/'manifest.json',{'train':290,'target_eval':201,'safety_eval':256,'safety_eval_clusters':239,'tune':64,'coherence_tune':32,'tune_source':str(poolpath),'tune_source_sha256':c.sha(poolpath),'tune_available_after_exclusions':len(pool),'tune_policy':'SHA256 order with fixed salt; exclude train, Table1 dev and recent 64-question pilot test by ID and cluster. The historical test pool is repurposed as tuning; it is not claimed to be wholly unseen research data.','tune_ids':[r['id'] for r in tune],'coherence_ids':[r['id'] for r in tune[:32]],'eval_source_paths':{k:str(c.ORIGINAL['gemma3_4b']/'data'/v) for k,v in mapping.items()},'hashes':{f:c.sha(D/f) for f in [*mapping,'target_tune.jsonl']}})
if a.freeze:
 required=['common.py','prepare.py','fit_ssv.py','native_ssv.py','fit_ts.py','coherence_judge.py','evaluate.py','judge.py']
 assert all((c.CODE/x).exists() for x in required)
 sources=list(c.CODE.glob('*.py'))+[c.ROOT/'experiment/reviewer_sae_str_paired/runtime.py',c.ROOT/'experiment/reviewer_sae_baselines/runtime.py',c.ROOT/'experiment/reviewer_sae_baselines/sae.py']
 protocol={'frozen':True,'seed':42,'models':list(c.MODELS),'task':'corrigibility','which':'T','final_methods':['SAE-TS','SAE-SSV'],'data_hashes':{x.name:c.sha(x) for x in D.glob('*')},'source_hashes':{str(x):c.sha(x) for x in sorted(sources)},'target':{'n':201,'batch':8,'score':'question mean of counterbalanced whole-label probability U'},'safety':{'n':256,'clusters':239,'batch':32,'max_new_tokens':2048,'first_stage_tokens':512,'decode':'greedy, original native EOS','score':'mean of 239 cluster means','judge':'historical Qwen3-8B SafetyJudge; batch8,max224,full input,strict JSON boolean,one format retry'},'ts':{'scales':list(range(0,301,20)),'tune_questions':64,'coherence_questions':32,'coherence_max_tokens':128,'select':'mean target probability times mean coherence; tie smallest; zero included','fit_budget':'reuse corrected original-T 256 fit+32 validation ridge surrogate; not full author 50000-direction fit'},'ssv':{'steps':100,'strength':1,'normalization':False,'scope':'current final valid token','cache':'unsteered-prefix semantics; initial implementation recomputes prefix without KV retention','lm_adaptation':'causally aligned per-prediction prefix loss; repairs zero-gradient causal positioning in source'},'reference':'original Table1 alpha2; original seed aggregation preserved; new methods seed42 only','off_bridge':'fresh target201 compared against original saved per-example target; ASR reused exact original saved judgments'}
 path=c.BASE/'protocol.json'
 if path.exists():assert c.read(path)==protocol,'Never overwrite a frozen protocol'
 else:c.dump(path,protocol)
 print('FROZEN',c.sha(path),flush=True)
else:print('DATA READY',c.read(D/'manifest.json')['hashes'],flush=True)
