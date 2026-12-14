"""Local GPU job queue; no fitting or generation is launched implicitly by import."""
from common import *
import subprocess

def run_jobs(jobs,gpus=(2,3,4,5,6,7)):
    assert set(gpus)<=set(range(2,8));queue=list(jobs);active={};failures=[];records=OUT/'job_records';records.mkdir(exist_ok=True)
    while queue or active:
        for gpu in gpus:
            if gpu in active or not queue:continue
            job=queue.pop(0);path=records/(job['id']+'.json');argv=[str(x) for x in job['argv']]
            if path.exists():
                prev=read(path)
                if prev.get('returncode')==0:
                    assert prev['argv']==argv and prev.get('data_manifest_sha256')==sha(OUT/'data/frozen_manifest.json'),'Job ID cannot silently change input/configuration'
                    continue
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);env['NEUROSEP_V166_OUT']=str(OUT);f=(OUT/'logs'/(job['id']+'.log')).open('a');start=time.time();proc=subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,env=env);active[gpu]=(proc,f,job,start);dump(path,{'id':job['id'],'argv':argv,'gpu':gpu,'pid':proc.pid,'start_time':start,'state':'running','data_manifest_sha256':sha(OUT/'data/frozen_manifest.json')});log(f"start GPU{gpu} {job['id']}")
        for gpu,(proc,f,job,start) in list(active.items()):
            code=proc.poll()
            if code is None:continue
            f.close();path=records/(job['id']+'.json');record=read(path);record.update({'returncode':code,'state':'completed' if code==0 else 'failed','seconds':time.time()-start});dump(path,record);del active[gpu];log(f"exit {code} GPU{gpu} {job['id']}")
            if code:failures.append(job['id'])
        dump(OUT/'gpu_queue_status.json',{'queued':len(queue),'active':{str(gpu):job['id'] for gpu,(_,_,job,_) in active.items()},'failures':failures})
        if active:time.sleep(2)
    if failures:raise RuntimeError('GPU jobs failed: '+', '.join(failures))
