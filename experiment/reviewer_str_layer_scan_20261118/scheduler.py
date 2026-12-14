"""Bounded independent layer workers; all inputs and stage outputs remain isolated."""
import argparse,concurrent.futures,fcntl,hashlib,json,os,queue,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep')
CODE=Path(__file__).resolve().parent
BASE=ROOT/'experiment/outputs/reviewer_str_layer_scan_20261118'
PYTHON='/home/hnyu/miniconda3/bin/python'
mutex=threading.Lock()

def dump(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def read(p):return json.loads(p.read_text())
def stamp():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def stage(layer,gpu,name,argv):
    if (BASE/'STOP_REQUESTED.json').exists():raise RuntimeError('Stop requested')
    folder=BASE/'layers'/f'layer_{layer:02d}'/'execution';folder.mkdir(parents=True,exist_ok=True)
    attempt=1+len(list(folder.glob(name+'.attempt*.json')))
    log=folder/f'{name}.attempt{attempt}.log';state=folder/f'{name}.attempt{attempt}.json'
    record={'layer':layer,'gpu':gpu,'stage':name,'args':argv,'started':stamp(),'status':'running','log':str(log)}
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),STR_SCAN_LAYER=str(layer),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
    with log.open('w') as f:
        process=subprocess.Popen([PYTHON,*argv],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        record['pid']=process.pid;dump(state,record)
        with mutex:print(stamp(),'START',layer,gpu,name,process.pid,flush=True)
        rc=process.wait()
    record.update(ended=stamp(),returncode=rc,status='complete' if rc==0 else 'failed');dump(state,record)
    with mutex:print(stamp(),'END',layer,gpu,name,rc,flush=True)
    if rc:raise RuntimeError(f'Layer {layer} {name} failed with {rc}; see {log}')

def worker(gpu,q):
    result=[]
    while True:
        try:layer=q.get_nowait()
        except queue.Empty:return result
        out=BASE/'layers'/f'layer_{layer:02d}'
        try:
            with (out/'worker.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                for name,script,args in [
                  ('F_directions','controls.py',['directions','--which','F','--seed','42']),
                  ('STR_training','train_tc.py',['--seed','42']),
                  ('S_directions','controls.py',['directions','--which','S','--seed','42']),
                  ('CAA_fit','controls.py',['fit','--which','S','--seed','42','--method','CAA']),
                  ('SSV_fit','controls.py',['fit','--which','S','--seed','42','--method','SSV']),
                  ('OPIUM_fit','controls.py',['fit','--which','S','--seed','42','--method','OPIUM']),
                  ('evaluation','evaluate.py',['--layer',str(layer),'--method','all'])]:
                    stage(layer,gpu,name,[str(CODE/script),*args])
                status={'layer':layer,'gpu':gpu,'complete':True,'ended':stamp()}
        except Exception as e:
            status={'layer':layer,'gpu':gpu,'complete':False,'ended':stamp(),'error':str(e)}
            with mutex:print('LAYER ERROR',json.dumps(status),flush=True)
        dump(out/'execution/worker_result.json',status);result.append(status);q.task_done()
        if (BASE/'STOP_REQUESTED.json').exists():return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpus',default='0,1,2,3,4,5,6');p.add_argument('--layers');a=p.parse_args()
    gpus=[int(x) for x in a.gpus.split(',')];assert len(set(gpus))==len(gpus) and all(x in range(8) for x in gpus)
    layers=[int(x) for x in a.layers.split(',')] if a.layers else [17,0,33]+[x for x in range(34) if x not in [17,0,33]]
    assert len(set(layers))==len(layers) and all(x in range(34) for x in layers)
    source_sha=hashlib.sha256((BASE/'source_binding.json').read_bytes()).hexdigest()
    for l in [0,17,33]:
        checked=read(BASE/'preflight'/f'layer_{l:02d}.json')
        assert checked['complete'] and checked['source_binding_sha256']==source_sha
        assert checked['protocol_sha256']==hashlib.sha256((BASE/'layers'/f'layer_{l:02d}'/'protocol.json').read_bytes()).hexdigest()
    assert read(BASE/'preflight/layer_17.json')['original_off_bridge']['max_absolute_U_error']<2e-4
    q=queue.Queue()
    for l in layers:q.put(l)
    with (BASE/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dump(BASE/'scheduler_invocation.json',{'started':stamp(),'pid':os.getpid(),'gpus':gpus,'layers':layers,'python':PYTHON,'scheduler_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            results=[r for future in [executor.submit(worker,gpu,q) for gpu in gpus] for r in future.result()]
        dump(BASE/'scheduler_result.json',{'ended':stamp(),'complete':len(results)==len(layers) and all(x['complete'] for x in results),'layers':results})
        if len(results)!=len(layers) or not all(x['complete'] for x in results):sys.exit(1)
