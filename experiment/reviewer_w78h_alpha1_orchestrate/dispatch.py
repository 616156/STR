"""Resume independent frozen evaluation groups on a bounded GPU pool."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/reviewer_w78h_same_source_alpha1_20261110'
PY = '/home/hnyu/miniconda3/bin/python'
CODE = ROOT / 'experiment/reviewer_w78h_alpha1_runtime'
MODELS = ('gemma3_4b', 'llama31_8b', 'gemma3_12b')
TASKS = ('truthfulness', 'sycophancy')
GROUPS = ('T', 'S42', 'S43', 'S44')


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def gpu_empty(gpu):
    proc = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                           '--format=csv,noheader'], capture_output=True, text=True, check=True)
    return not proc.stdout.strip()


def build_jobs():
    jobs = []
    # Round robin across models and groups; evaluate the newly changed Truth test first.
    for task in TASKS:
        for group in GROUPS:
            for model in MODELS:
                name = f'target__{model}__{task}__{group}'
                cmd = [PY, str(CODE / 'target_worker.py'), '--base', str(BASE),
                       '--model', model, '--task', task, '--groups', group,
                       '--splits', 'test', '--mode', 'target']
                jobs.append(dict(name=name, kind='target', model=model, task=task,
                                 group=group, command=cmd))
    # Larger models first to reduce the final scheduling tail.
    for group in GROUPS:
        for task in TASKS:
            for model in reversed(MODELS):
                name = f'safety__{model}__{task}__{group}'
                cmd = [PY, str(CODE / 'generate_safety.py'), '--base', str(BASE),
                       '--model', model, '--task', task, '--groups', group, '--batch', '64']
                jobs.append(dict(name=name, kind='safety', model=model, task=task,
                                 group=group, command=cmd))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    gpus = [int(x) for x in args.gpus.split(',')]
    assert len(gpus) == len(set(gpus))
    folder = BASE / 'workers/dispatch'
    folder.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    frozen = folder / 'jobs.json'
    if frozen.exists():
        assert read(frozen) == jobs, 'Frozen command list changed'
    else:
        dump(frozen, jobs)
    if args.dry_run:
        print(json.dumps(dict(jobs=len(jobs), gpus=gpus, path=str(frozen))))
        return
    completed, pending, active, history = [], [], {}, []
    for job in jobs:
        marker = folder / job['name'] / 'complete.json'
        if marker.exists():
            value = read(marker)
            assert value['command'] == job['command'] and value['returncode'] == 0
            completed.append(job['name'])
        else:
            pending.append(job)
    def state(status, **extra):
        dump(folder / 'state.json', dict(status=status, pid=os.getpid(), updated=time.time(),
             total=len(jobs), completed=completed, pending=[j['name'] for j in pending],
             active={str(g): rec for g, (_, rec) in active.items()}, history=history, **extra))
    while pending or active:
        for gpu, (child, record) in list(active.items()):
            if child.poll() is None:
                continue
            record.update(returncode=child.returncode, finished=time.time())
            history.append(record)
            del active[gpu]
            if child.returncode != 0:
                state('failed', failed=record)
                # Leave other jobs running; they own disjoint outputs and remain useful.
                raise SystemExit(child.returncode)
            dump(folder / record['name'] / 'complete.json', record)
            completed.append(record['name'])
            print(json.dumps(dict(event='complete', **record)), flush=True)
        for gpu in gpus:
            if not pending:
                break
            if gpu in active or (BASE / 'workers' / f'reserve_gpu{gpu}').exists() or not gpu_empty(gpu):
                continue
            job = pending.pop(0)
            work = folder / job['name']
            work.mkdir(parents=True, exist_ok=True)
            log = work / 'worker.log'
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
            with log.open('a') as stream:
                child = subprocess.Popen(job['command'], cwd=ROOT, env=env, stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            record = dict(**job, gpu=gpu, pid=child.pid, started=time.time(), log=str(log))
            active[gpu] = (child, record)
            dump(work / 'launch.json', record)
            print(json.dumps(dict(event='launch', **record)), flush=True)
        state('running')
        time.sleep(15)
    state('complete')
    print('ALL TARGET AND NONSHARED SAFETY JOBS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
