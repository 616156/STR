"""Run six evaluation branches and two independent Qwen judge shards."""
from pathlib import Path
import fcntl, hashlib, json, os, subprocess, time

ROOT=Path('/home/hnyu/NeuroSep')
BASE=ROOT/'experiment/outputs/reviewer_sae_project_alpha2_20261112'
CODE=ROOT/'experiment/reviewer_sae_project_alpha2'
PYTHON='/home/hnyu/miniconda3/bin/python'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2)+'\n')

def main():
    protocol=json.loads((BASE/'protocol.json').read_text());digest=sha(BASE/'protocol.json')
    assert protocol['frozen'] and protocol['vector_strategy']=='common_b'
    assert sha(CODE/'evaluate.py')==protocol['evaluation_source_sha256']
    assert sha(CODE/'judge.py')==protocol['judge_source_sha256']
    lock=(BASE/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    logdir=BASE/'logs';logdir.mkdir(exist_ok=True)
    assert not (BASE/'launch.json').exists(),'Existing launch: inspect before restarting individual workers'
    specs=[]
    for i,model in enumerate(protocol['models']):
        for j,which in enumerate(['T','S']):
            specs.append((i*2+j,model+'_'+which,[PYTHON,'-u',str(CODE/'evaluate.py'),'--model',model,'--which',which,'--protocol-sha256',digest]))
    for shard in range(2):
        specs.append((6+shard,'judge_'+str(shard),[PYTHON,'-u',str(CODE/'judge.py'),'--shard',str(shard),'--protocol-sha',digest,'--watch']))
    workers=[]
    for gpu,name,cmd in specs:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        log=(logdir/(name+'.log')).open('w')
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        workers.append((p,log,{'name':name,'gpu':gpu,'pid':p.pid,'command':cmd,'log':str(logdir/(name+'.log'))}))
    dump(BASE/'launch.json',{'protocol_sha256':digest,'workers':[v for _,_,v in workers],'started_unix':time.time()})
    print('Started 6 evaluation workers and 2 judge shards.',flush=True)
    done=set()
    while len(done)<len(workers):
        for p,log,meta in workers:
            if meta['name'] in done:continue
            status=p.poll()
            if status is not None:
                log.close();done.add(meta['name'])
                dump(logdir/(meta['name']+'.exit.json'),dict(meta,exit_code=status,finished_unix=time.time()))
                print(meta['name'],'exit',status,flush=True)
        time.sleep(2)
    statuses={v['name']:p.returncode for p,_,v in workers}
    dump(BASE/'launch_complete.json',{'protocol_sha256':digest,'exit_codes':statuses,'complete':all(v==0 for v in statuses.values())})
    assert all(v==0 for v in statuses.values()),statuses

if __name__=='__main__':main()
