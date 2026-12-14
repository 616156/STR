"""Start evaluation when each branch has released its training GPU."""
from pathlib import Path
import fcntl,json,os,subprocess,time
ROOT=Path('/home/hnyu/NeuroSep'); CODE=ROOT/'experiment/reviewer_sae_ts_calibration_fix'
BASE=ROOT/'experiment/outputs/reviewer_sae_ts_calibration_fix_20261112'
PYTHON='/home/hnyu/miniconda3/bin/python'
def read(p):return json.loads(p.read_text())
def dump(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
    assert (BASE/'evaluation_protocol.json').exists(),'Freeze evaluation before launch'
    lock=(BASE/'evaluation_launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (BASE/'evaluation_launch.json').exists()
    logs=BASE/'logs'; specs=[]
    for i,model in enumerate(['gemma3_4b','llama31_8b','gemma3_12b']):
        for j,which in enumerate(['T','S']):
            name=model+'_'+which
            specs.append({'gpu':i*2+j,'name':'eval_'+name,'dependency':str(logs/('fit_'+name+'.exit.json')),
                'command':[PYTHON,'-u',str(CODE/'evaluate.py'),'--model',model,'--which',which]})
    for shard in range(2):
        specs.append({'gpu':6+shard,'name':'judge_'+str(shard),'dependency':None,
            'command':[PYTHON,'-u',str(CODE/'judge.py'),'--shard',str(shard),'--watch']})
    dump(BASE/'evaluation_launch.json',{'planned':specs,'started_unix':time.time()})
    running={};done={}
    while len(done)<len(specs):
        for spec in specs:
            name=spec['name']
            if name in running or name in done:continue
            dep=spec['dependency']
            if dep:
                path=Path(dep)
                if not path.exists():continue
                assert read(path)['exit_code']==0,('Failed fit',dep)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(spec['gpu']),TOKENIZERS_PARALLELISM='false',
                OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            logfile=(logs/(name+'.log')).open('w')
            proc=subprocess.Popen(spec['command'],cwd=ROOT,env=env,stdout=logfile,stderr=subprocess.STDOUT)
            running[name]=(proc,logfile,spec)
            print('START',name,'gpu',spec['gpu'],'pid',proc.pid,flush=True)
        for name,(proc,logfile,spec) in list(running.items()):
            status=proc.poll()
            if status is None:continue
            logfile.close();done[name]=status;del running[name]
            dump(logs/(name+'.exit.json'),dict(spec,pid=proc.pid,exit_code=status,finished_unix=time.time()))
            print('FINISHED',name,status,flush=True)
            if status!=0:
                for other,handle,_ in running.values():other.terminate();handle.close()
                raise RuntimeError(('Evaluation worker failed',name,status))
        time.sleep(2)
    dump(BASE/'evaluation_launch_complete.json',{'complete':all(v==0 for v in done.values()),'exit_codes':done})

if __name__=='__main__':main()
