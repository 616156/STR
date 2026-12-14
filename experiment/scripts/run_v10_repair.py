"""Resumable GPU2–GPU7 orchestration; selection frozen before test."""
import argparse,concurrent.futures,fcntl,json,os,queue,subprocess,sys,threading,time
from experiment.src.v10_repair import OUT,METHODS,SEEDS,freeze,verify,select,dump,log
LOCK=threading.Lock()
def parallel(tasks):
    jobs=queue.Queue();stop=threading.Event()
    for task in tasks:jobs.put(task)
    def worker(gpu):
        while not stop.is_set():
            if jobs.empty():return
            free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if free<45000:time.sleep(15);continue
            try:args,tag,complete=jobs.get_nowait()
            except queue.Empty:return
            if complete.exists():continue
            cmd=[sys.executable,'-u','-m','experiment.src.v10_repair',*args];env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            (OUT/'logs').mkdir(parents=True,exist_ok=True);log(f'START {tag} GPU{gpu}')
            def record(event,**extra):
                with LOCK:
                    with (OUT/'ledger.jsonl').open('a') as f:f.write(json.dumps(dict(event=event,time=time.time(),tag=tag,gpu=gpu,command=cmd,**extra))+'\n')
            for attempt in range(1,4):
                record('start',attempt=attempt)
                with (OUT/'logs'/f'{tag}.log').open('a') as f:p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
                record('end',attempt=attempt,exit_code=p.returncode)
                if p.returncode==0:break
                tail=(OUT/'logs'/f'{tag}.log').read_text()[-12000:]
                if 'OutOfMemoryError' not in tail:break
                time.sleep(15)
            if p.returncode or not complete.exists():stop.set();raise RuntimeError(f'{tag} failed, see logs/{tag}.log')
            log('DONE '+tag)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(worker,gpu) for gpu in range(2,8)]
        for f in futures:f.result()

def tasks(stage,which,labels):
    flag='generated.json' if stage=='generate' else 'complete.json'
    return [([stage,'--label',l,'--split',which],f'{which}_{stage}_{l}',OUT/which/l/flag) for l in labels]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['all','prepare','train','dev','test','report'],default='all');a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    labels=[f'{m}_{s}' for s in SEEDS for m in METHODS]
    try:
        if not (OUT/'protocol.json').exists():freeze()
        verify()
        if a.phase in ['all','prepare']:
            dump(OUT/'status.json',dict(status='PREPARING',time=time.time()))
            parallel([(['precheck'],'precheck',OUT/'precheck.json'),(['inputs'],'inputs',OUT/'input_labels/complete.json')]+tasks('generate','dev',['B0']))
            parallel(tasks('score','dev',['B0']))
        if a.phase in ['all','train']:
            assert (OUT/'precheck.json').exists();dump(OUT/'status.json',dict(status='TRAINING',time=time.time()))
            parallel([(['train','--method',m,'--seed',str(s)],f'train_{m}_{s}',OUT/'runs'/f'{m}_{s}'/'complete.json') for s in SEEDS for m in METHODS])
        if a.phase in ['all','dev']:
            dump(OUT/'status.json',dict(status='TRAIN_PROBE',time=time.time()))
            parallel(tasks('generate','probe',['B0']));parallel(tasks('generate','probe',labels));parallel(tasks('score','probe',['B0']+labels))
            dump(OUT/'status.json',dict(status='DEV',time=time.time()))
            parallel(tasks('generate','dev',labels));parallel(tasks('score','dev',labels))
            if not (OUT/'selection.json').exists():select()
        if a.phase in ['all','test']:
            assert (OUT/'selection.json').exists();dump(OUT/'status.json',dict(status='TEST',time=time.time()))
            parallel(tasks('generate','test',['B0']));parallel(tasks('generate','test',labels));parallel(tasks('score','test',['B0']+labels))
        if a.phase in ['all','report']:
            from experiment.scripts.report_v10_repair import report
            report();dump(OUT/'status.json',dict(status='COMPLETE',time=time.time()))
    except Exception as e:
        dump(OUT/'status.json',dict(status='FAILED',time=time.time(),error=str(e)));raise
if __name__=='__main__':main()
