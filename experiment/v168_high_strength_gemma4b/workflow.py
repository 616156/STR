from scheduler import *
from evaluate import config
import argparse

def unique(configs):return list({c['control_id']:c for c in configs}.values())
def configs_for(which):
    cs=[]
    if which in ['T','F']:
        cs.append(config(which))
        if which=='T':
            for method in ['CAA','LP']:
                for alpha in [.5,1,2]:cs.append(config(which,method,42,alpha))
        for seed in [42,43,44]:
            for method in (['SSV','OPIUM'] if which=='T' else ['OPIUM']):
                for alpha in [.5,1,2]:cs.append(config(which,method,seed,alpha))
    else:
        for seed in [42,43,44]:
            cs.append(config('S','off',seed))
            for method in ['CAA','LP','SSV','OPIUM']:
                for alpha in [.5,1,2]:cs.append(config('S',method,seed,alpha))
    return cs

def wait_paths(paths):
    while not all(p.exists() for p in paths):
        if (OUT/'STOP_REQUESTED.json').exists():raise RuntimeError('Stopped by user')
        failures=[p for p in (OUT/'jobs').glob('*.json') if read(p).get('state')=='failed']
        if failures:raise RuntimeError('Upstream failure: '+str(failures[0]))
        time.sleep(10)

def evaluate_many(configs,split,gpus):
    jobs=[]
    for cfg in unique(configs):
        path=OUT/'configs'/(cfg['control_id']+'.json');dump(path,cfg);jobs.append(script_job(f"eval_{split}_{cfg['control_id']}",'evaluate.py','--config',path,'--split',split))
    jobs_run(jobs,gpus)
    jobs=[]
    for shard in range(len(gpus)):
        path=OUT/'score_manifests'/f'{split}_{gpus[0]}_{shard}.json';dump(path,{'configs':unique(configs)[shard::len(gpus)],'split':split});jobs.append(script_job(f'score_{split}_{gpus[0]}_{shard}','score.py','--manifest',path))
    jobs_run(jobs,gpus)

def early():
    expected=[OUT/'controls'/f'{w}_{method}_seed{seed}'/'complete.json' for seed in [42,43,44] for w,method in [('T','SSV'),('T','OPIUM'),('F','OPIUM')]];wait_paths(expected)
    jobs_run([script_job('check_continuation','check_continuation.py'),script_job('fidelity_F','fidelity.py','--which','F')],gpus=(5,6,7));cs=configs_for('T')+configs_for('F');dump(OUT/'TF_dev_configs.json',cs);evaluate_many(cs,'dev',(5,6,7));dump(OUT/'TF_development_complete.json',{'n_configs':len(cs)})

def student():
    wait_paths([OUT/'initial_training_complete.json']);jobs_run([script_job(f'directions_S_{seed}','controls.py','directions','--which','S','--seed',str(seed)) for seed in [42,43,44]],gpus=(2,3,4))
    jobs=[]
    for seed in [42,43,44]:
        for method in ['SSV','OPIUM']:jobs.append(script_job(f'fit_S_{method}_{seed}','controls.py','fit','--which','S','--seed',str(seed),'--method',method))
        jobs.append(script_job(f'fidelity_S_{seed}','fidelity.py','--which','S','--seed',str(seed)))
    jobs_run(jobs,gpus=(2,3,4));wait_paths([OUT/'jobs/check_continuation.json']);assert read(OUT/'jobs/check_continuation.json').get('returncode')==0;cs=configs_for('S');dump(OUT/'S_dev_configs.json',cs);evaluate_many(cs,'dev',(2,3,4));dump(OUT/'S_development_complete.json',{'n_configs':len(cs)})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['early','student']);a=p.parse_args();early() if a.stage=='early' else student()
