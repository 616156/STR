"""Run V11 stages, reusing the tested V10 GPU queue without modifying its source."""
import argparse, concurrent.futures, fcntl, json, os, queue, subprocess, sys, threading, time
from experiment.src import v11_multilayer as v
LOCK=threading.Lock()

def parallel(tasks):
    jobs=queue.Queue();stop=threading.Event()
    for task in tasks:jobs.put(task)
    def worker(gpu):
        while not stop.is_set():
            try:args,tag,complete=jobs.get_nowait()
            except queue.Empty:return
            if complete.exists():continue
            while int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<45000:
                if stop.wait(15):return
            cmd=[sys.executable,'-u','-m','experiment.src.v11_multilayer',*args]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            (v.OUT/'logs').mkdir(parents=True,exist_ok=True);v.log(f'START {tag} GPU{gpu}')
            def record(event,**extra):
                with LOCK:
                    with (v.OUT/'ledger.jsonl').open('a') as f:f.write(json.dumps(dict(event=event,time=time.time(),tag=tag,gpu=gpu,command=cmd,**extra))+'\n')
            for attempt in range(1,4):
                record('start',attempt=attempt)
                with (v.OUT/'logs'/f'{tag}.log').open('a') as f:p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
                record('end',attempt=attempt,exit_code=p.returncode)
                if p.returncode==0 or 'OutOfMemoryError' not in (v.OUT/'logs'/f'{tag}.log').read_text()[-12000:]:break
                time.sleep(15)
            if p.returncode or not complete.exists():stop.set();raise RuntimeError(f'{tag} failed; see logs/{tag}.log')
            v.log('DONE '+tag)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(worker,gpu) for gpu in range(2,8)]
        for f in futures:f.result()

def tasks(stage,which,labels):
    flag='generated.json' if stage=='generate' else 'complete.json'
    return [([stage,'--label',l,'--split',which],f'{which}_{stage}_{l}',v.OUT/which/l/flag) for l in labels]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['all','prepare','train','dev','test','report'],default='all');a=ap.parse_args()
    v.OUT.mkdir(parents=True,exist_ok=True);lock=(v.OUT/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    labels=[f'{m}_{s}' for s in v.SEEDS for m in v.METHODS]
    def status(s):v.dump(v.OUT/'status.json',dict(status=s,time=time.time()))
    try:
        v.prepare();v.verify()
        if a.phase in ['all','prepare']:
            status('PREPARING');parallel([(['features'],'features',v.OUT/'features.pt')]);parallel([(['precheck'],'precheck',v.OUT/'precheck.json')])
        if a.phase in ['all','train']:
            status('TRAINING');parallel([(['train','--method',m,'--seed',str(s)],f'train_{m}_{s}',v.OUT/f'runs/{m}_{s}/complete.json') for s in v.SEEDS for m in v.TRAINED]);v.combine()
        if a.phase in ['all','dev']:
            status('PROBE_DEV')
            for which in ['probe','dev']:parallel(tasks('generate',which,labels));parallel(tasks('score',which,labels))
            if not (v.OUT/'selection.json').exists():v.select()
            sensitivity=[f'{m}_42_a{alpha}' for m in v.METHODS for alpha in [.5,2.]]
            status('DEV_STRENGTH');parallel(tasks('generate','dev',sensitivity));parallel(tasks('score','dev',sensitivity))
        if a.phase in ['all','test']:
            assert (v.OUT/'selection.json').exists();status('TEST');parallel(tasks('generate','test',labels));parallel(tasks('score','test',labels))
        if a.phase in ['all','report']:
            from experiment.scripts.report_v11_multilayer import report
            report();status('COMPLETE')
    except Exception as e:v.dump(v.OUT/'status.json',dict(status='FAILED',time=time.time(),error=str(e)));raise

if __name__=='__main__':main()
