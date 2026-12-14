"""Six independent branch refits; one idle H200 per branch."""
from pathlib import Path
import fcntl,json,os,subprocess,time
ROOT=Path('/home/hnyu/NeuroSep')
CODE=ROOT/'experiment/reviewer_sae_ts_calibration_fix'
BASE=ROOT/'experiment/outputs/reviewer_sae_ts_calibration_fix_20261112'
PYTHON='/home/hnyu/miniconda3/bin/python'

def dump(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def main():
    lock=(BASE/'fit_launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (BASE/'fit_launch.json').exists()
    logs=BASE/'logs';logs.mkdir(exist_ok=True)
    workers=[]
    for i,model in enumerate(['gemma3_4b','llama31_8b','gemma3_12b']):
        for j,which in enumerate(['T','S']):
            gpu=2*i+j;name=f'fit_{model}_{which}'
            command=[PYTHON,'-u',str(CODE/'fit.py'),'--model',model,'--which',which]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false',
                OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            logfile=(logs/(name+'.log')).open('w')
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=logfile,stderr=subprocess.STDOUT)
            meta={'name':name,'gpu':gpu,'pid':process.pid,'command':command}
            workers.append((process,logfile,meta))
    dump(BASE/'fit_launch.json',{'started_unix':time.time(),'workers':[x[2] for x in workers]})
    print('Started 6 SAE-TS calibrated refits on GPUs0-5',flush=True)
    done=set()
    while len(done)<len(workers):
        for proc,log,meta in workers:
            if meta['name'] in done:continue
            code=proc.poll()
            if code is not None:
                done.add(meta['name']);log.close()
                dump(logs/(meta['name']+'.exit.json'),dict(meta,exit_code=code,finished_unix=time.time()))
                print(meta['name'],'exit',code,flush=True)
        time.sleep(2)
    statuses={meta['name']:p.returncode for p,_,meta in workers}
    dump(BASE/'fit_launch_complete.json',{'complete':all(x==0 for x in statuses.values()),'exit_codes':statuses})
    assert all(x==0 for x in statuses.values()),statuses

if __name__=='__main__':main()
