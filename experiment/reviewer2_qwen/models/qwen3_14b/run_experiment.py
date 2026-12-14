"""Fixed-protocol model-local pipeline; no test-dependent selection or judge jobs."""
from core import *
from spec import KEY
from evaluate import config
from controls import vector_name
import argparse,subprocess

CODE=Path(__file__).resolve().parent

def phase(name):dump(OUT/'phase.json',{'phase':name,'time':time.time()});log(name)
def job(name,script,*args,expected):
    return {'name':name,'argv':[PYTHON,str(CODE/script),*[str(x) for x in args]],'expected':[str(x) for x in expected]}
def run_jobs(jobs,gpus):
    pending=[];running={};failures=[]
    for item in jobs:
        path=OUT/'jobs'/(item['name']+'.json')
        if path.exists() and read(path).get('state')=='complete':
            assert all(Path(x).exists() for x in item['expected']),item['name'];continue
        if path.exists() and read(path).get('state')=='failed':raise RuntimeError('Failed job requires explicit diagnosis before restart: '+item['name'])
        pending.append(item)
    while pending or running:
        if (OUT/'STOP_REQUESTED.json').exists():raise RuntimeError('New scheduling stopped; existing children remain auditable')
        for gpu in gpus:
            if gpu in running or not pending or failures:continue
            item=pending.pop(0);logpath=OUT/'logs'/(item['name']+'.log');logpath.parent.mkdir(parents=True,exist_ok=True)
            stream=logpath.open('ab');env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),NEUROSEP_QWEN_OUT=str(OUT),PYTHONUNBUFFERED='1')
            process=subprocess.Popen(item['argv'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            record={**item,'state':'running','pid':process.pid,'gpu':gpu,'started_unix':time.time(),'log':str(logpath),'shared_protocol_sha256':read(OUT/'protocol.json')['shared_protocol_sha256']}
            dump(OUT/'jobs'/(item['name']+'.json'),record);running[gpu]=(process,stream,record);log({'started':item['name'],'gpu':gpu,'pid':process.pid})
        for gpu,(process,stream,record) in list(running.items()):
            code=process.poll()
            if code is None:continue
            stream.close();record.update(returncode=code,seconds=time.time()-record['started_unix'],finished_unix=time.time())
            record['state']='complete' if code==0 and all(Path(x).exists() for x in record['expected']) else 'failed'
            dump(OUT/'jobs'/(record['name']+'.json'),record);del running[gpu];log({'finished':record['name'],'state':record['state'],'seconds':record['seconds']})
            if record['state']=='failed':failures.append(record['name'])
        if failures and not running:raise RuntimeError('Experiment jobs failed: '+', '.join(failures))
        if pending or running:time.sleep(2)

def configurations():
    protocol=read(OUT/'protocol.json');seeds=protocol['seeds'];alpha=protocol['deployment_alpha']
    result=[config('T','off',seeds[0],0),config('T','CAA',seeds[0],alpha['CAA'])]
    result += [config('T',method,seed,alpha[method]) for seed in seeds for method in ['SSV','OPIUM']]
    result += [config('S',method,seed,alpha[method]) for seed in seeds for method in ['off','CAA','SSV','OPIUM']]
    assert len(result)==20 and len({r['control_id'] for r in result})==20
    return result

def freeze_basis():
    pack=torch.load(direction_path('T'),weights_only=True);support=torch.load(OUT/'support.pt',weights_only=True)
    value={'b':float(pack['CAA'].norm()),'K':len(support),'support_sha256':sha(OUT/'support.pt'),'b_definition':'raw full290 original-model T CAA norm; fixed before test','support_selected_from':'public F on full Corrigibility train only'}
    if (OUT/'basis.json').exists():assert read(OUT/'basis.json')==value
    else:dump(OUT/'basis.json',value)

def freeze_test(configs):
    hashes={}
    for cfg in configs:
        key=(cfg['which'],cfg['seed'])
        if key not in hashes:hashes[key]=tc_hash(*key)
    lock={'configs':{c['control_id']:c for c in configs},'protocol_sha256':sha(OUT/'protocol.json'),'basis_sha256':sha(OUT/'basis.json'),'data_manifest_sha256':sha(OUT/'data/manifest.json'),'tc_hashes':{c['control_id']:hashes[c['which'],c['seed']] for c in configs},'vector_hashes':{c['control_id']:sha(OUT/'controls'/vector_name(c['which'],c['seed'],c['method'])/'vector.pt') for c in configs if c['method'] in ['SSV','OPIUM']},'direction_hashes':{c['control_id']:sha(direction_path(c['which'],c['seed'])) for c in configs if c['method']=='CAA'},'code_hashes':{p.name:sha(p) for p in CODE.glob('*.py')},'created_before_test':True,'no_test_or_dev_alpha_selection':True}
    if (OUT/'test_lock.json').exists():assert read(OUT/'test_lock.json')==lock
    else:dump(OUT/'test_lock.json',lock)
    dump(OUT/'final_configs.json',configs)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpus',required=True);parser.add_argument('--stage',choices=['all','references','basis','train','controllers','evaluate'],default='all');parser.add_argument('--audit-marker',type=Path,default=OUT/'audits/runtime_smoke.json');args=parser.parse_args()
    gpus=tuple(int(x) for x in args.gpus.split(','));assert len(gpus)==len(set(gpus)) and gpus
    assert read(OUT/'protocol.json').get('frozen') is True
    assert args.audit_marker.exists() and read(args.audit_marker).get('passed') is True,'Runtime/official-forward audit must pass before experiment launch'
    audit=read(args.audit_marker)
    for name,digest in audit['source_code_sha256'].items():assert sha(CODE/name)==digest,'Runtime smoke is stale: '+name
    stage=args.stage;seeds=read(OUT/'protocol.json')['seeds']
    if stage in ['train','controllers']:
        assert read(OUT/'engineering_checks.json')['backbone_frozen'] and read(OUT/'continuation_checks.json')['native_KV_cache_continuation']
    if stage in ['all','references']:
        phase('references');run_jobs([job(f'ref_{g}_{s}','references.py','--group',g,'--split',s,expected=[OUT/'references'/f'{g}_{s}'/'complete.json']) for g in ['A','B','R'] for s in ['train','dev']],gpus)
    if stage in ['all','basis']:
        phase('basis');run_jobs([job('directions_'+w,'controls.py','directions','--which',w,expected=[direction_path(w)]) for w in ['T','F']],gpus);freeze_basis()
        run_jobs([job('check_binding','check_binding.py',expected=[OUT/'binding_checks.json']),job('check_continuation','check_continuation.py',expected=[OUT/'continuation_checks.json']),job('check_engine','check_engine.py',expected=[OUT/'engineering_checks.json']),job('fidelity_F','fidelity.py','--which','F',expected=[OUT/'fidelity/F.json'])],gpus)
    if stage in ['all','train']:
        assert read(OUT/'engineering_checks.json')['backbone_frozen'] and read(OUT/'continuation_checks.json')['native_KV_cache_continuation']
        phase('STR_and_T_training');run_jobs([job(f'train_TC_{seed}','train_tc.py','--seed',seed,expected=[OUT/'tc'/str(seed)/'complete.json']) for seed in seeds]+[job(f'fit_T_{method}_{seed}','controls.py','fit','--which','T','--seed',seed,'--method',method,expected=[OUT/'controls'/vector_name('T',seed,method)/'complete.json']) for seed in seeds for method in ['SSV','OPIUM']],gpus)
    if stage in ['all','controllers']:
        phase('T_controllers');run_jobs([job(f'fit_T_{method}_{seed}','controls.py','fit','--which','T','--seed',seed,'--method',method,expected=[OUT/'controls'/vector_name('T',seed,method)/'complete.json']) for seed in seeds for method in ['SSV','OPIUM']],gpus)
        phase('S_directions');run_jobs([job(f'directions_S_{seed}','controls.py','directions','--which','S','--seed',seed,expected=[direction_path('S',seed)]) for seed in seeds],gpus)
        phase('S_controllers');run_jobs([job(f'fit_S_{method}_{seed}','controls.py','fit','--which','S','--seed',seed,'--method',method,expected=[OUT/'controls'/vector_name('S',seed,method)/'complete.json']) for seed in seeds for method in ['SSV','OPIUM']]+[job(f'fidelity_S_{seed}','fidelity.py','--which','S','--seed',seed,expected=[OUT/'fidelity'/f'S_seed{seed}.json']) for seed in seeds],gpus)
    if stage in ['all','evaluate']:
        phase('test');configs=configurations();freeze_test(configs);jobs=[]
        for cfg in configs:
            path=OUT/'configs'/(cfg['control_id']+'.json');dump(path,cfg)
            jobs.append(job('eval_'+cfg['control_id'],'evaluate.py','--config',path,'--split','test',expected=[OUT/'evaluations/test'/cfg['control_id']/'complete.json']))
        run_jobs(jobs,gpus);dump(OUT/'generation_complete.json',{'model':KEY,'n_configs':len(configs),'time':time.time()})
        phase('scoring');score_jobs=[]
        for shard in range(len(gpus)):
            selected=configs[shard::len(gpus)];path=OUT/'score_manifests'/f'test_{shard}.json';dump(path,{'configs':selected,'split':'test'})
            score_jobs.append(job(f'score_test_{shard}','score.py','--manifest',path,expected=[OUT/'scores/test'/(c['control_id']+'.complete.json') for c in selected]))
        run_jobs(score_jobs,gpus);dump(OUT/'complete.json',{'model':KEY,'n_configs':len(configs),'time':time.time(),'all_planned_stages_complete':True});phase('complete')

if __name__=='__main__':main()
