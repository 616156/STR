from core import *
import subprocess

def jobs_run(jobs,gpus=(2,3,4,5,6,7)):
    assert set(gpus)<=set(range(2,8));pending=list(jobs);active={};folder=OUT/'jobs';folder.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    while pending or active:
        if (OUT/'STOP_REQUESTED.json').exists():
            for p,f,*_ in active.values():p.terminate()
            raise RuntimeError('Stopped by user')
        for gpu in gpus:
            if gpu in active or not pending:continue
            job=pending.pop(0);argv=[str(x) for x in job['argv']];path=folder/(job['id']+'.json')
            if path.exists() and read(path).get('returncode')==0:
                old=read(path);assert old['argv']==argv and old['protocol_sha256']==sha(OUT/'protocol.json');continue
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);env['NEUROSEP_V168_OUT']=str(OUT);f=(OUT/'logs'/(job['id']+'.log')).open('a');proc=subprocess.Popen(argv,env=env,stdout=f,stderr=subprocess.STDOUT);active[gpu]=(proc,f,job,time.time());dump(path,{'id':job['id'],'argv':argv,'pid':proc.pid,'gpu':gpu,'state':'running','protocol_sha256':sha(OUT/'protocol.json')});log(f"GPU{gpu} start {job['id']}")
        for gpu,(p,f,j,start) in list(active.items()):
            rc=p.poll()
            if rc is None:continue
            f.close();path=folder/(j['id']+'.json');r=read(path);r.update({'state':'complete' if rc==0 else 'failed','returncode':rc,'seconds':time.time()-start});dump(path,r);del active[gpu];log(f"GPU{gpu} exit {rc} {j['id']}")
            if rc:
                for pp,ff,*_ in active.values():pp.terminate();ff.close()
                raise RuntimeError('Job failed: '+j['id'])
        dump(OUT/'queue_status.json',{'pending':len(pending),'active':{str(g):j['id'] for g,(_,_,j,_) in active.items()}})
        if active:time.sleep(2)

def script_job(tag,script,*args):return {'id':tag,'argv':[PYTHON,Path(__file__).parent/script,*args]}
if __name__=='__main__':jobs_run([script_job(f'ref_{g}_{s}','references.py','--group',g,'--split',s) for g in ['A','B','R'] for s in ['train','dev']])
