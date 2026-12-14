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
                for alpha in [.25,.5,1,2]:cs.append(config(which,method,42,alpha))
        for seed in [42,43,44]:
            for method in (['SSV','OPIUM'] if which=='T' else ['OPIUM']):
                for alpha in [.25,.5,1,2]:cs.append(config(which,method,seed,alpha))
    else:
        for seed in [42,43,44]:
            cs.append(config('S','off',seed))
            for method in ['CAA','LP','SSV','OPIUM']:
                for alpha in [.25,.5,1,2]:cs.append(config('S',method,seed,alpha))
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
    jobs=[];score_tag=hashlib.sha256(json.dumps({'control_ids':[c['control_id'] for c in unique(configs)],'n_shards':len(gpus)}).encode()).hexdigest()[:12]
    for shard in range(len(gpus)):
        path=OUT/'score_manifests'/f'{split}_{score_tag}_{shard}.json';dump(path,{'configs':unique(configs)[shard::len(gpus)],'split':split});jobs.append(script_job(f'score_{split}_{score_tag}_{shard}','score.py','--manifest',path))
    jobs_run(jobs,gpus)
