"""Run the frozen small-subset native-scale pilot without changing prior runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/reviewer_w78h_native_scale_pilot_20261110'
CODE = ROOT / 'experiment/reviewer_w78h_native_scale_runtime'
PY = '/home/hnyu/miniconda3/bin/python'
MODELS = ('gemma3_12b', 'llama31_8b', 'gemma3_4b')
TASKS = ('truthfulness', 'sycophancy')


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def gpu_empty(gpu):
    result = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                             '--format=csv,noheader'], capture_output=True, text=True, check=True)
    return not result.stdout.strip()


def jobs():
    result = []
    for model in MODELS:
        for task in TASKS:
            name = f'target__{model}__{task}__T_S42'
            command = [PY, str(CODE / 'target_worker.py'), '--base', str(BASE),
                       '--model', model, '--task', task, '--groups', 'T,S42',
                       '--splits', 'test', '--mode', 'target']
            result.append(dict(name=name, kind='target', model=model, task=task,
                               group='T,S42', command=command))
    for model in MODELS:
        for group in ('T', 'S42'):
            for task in TASKS:
                name = f'safety__{model}__{task}__{group}'
                command = [PY, str(CODE / 'generate_safety.py'), '--base', str(BASE),
                           '--model', model, '--task', task, '--groups', group,
                           '--batch', '64']
                result.append(dict(name=name, kind='safety', model=model, task=task,
                                   group=group, command=command))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    gpus = [int(gpu) for gpu in args.gpus.split(',')]
    assert len(set(gpus)) == len(gpus) and set(gpus) <= set(range(7))
    folder = BASE / 'workers/dispatch'
    manifest = jobs()
    frozen = folder / 'jobs.json'
    if frozen.exists():
        assert read(frozen) == manifest, 'Frozen jobs changed'
    else:
        dump(frozen, manifest)
    if args.dry_run:
        print(json.dumps(dict(jobs=len(manifest), gpus=gpus)))
        return
    complete, pending, active, history = [], [], {}, []
    for job in manifest:
        marker = folder / job['name'] / 'complete.json'
        if marker.exists():
            old = read(marker)
            assert old['command'] == job['command'] and old['returncode'] == 0
            complete.append(job['name'])
        else:
            pending.append(job)

    def state(status, **extra):
        dump(folder / 'state.json', dict(status=status, pid=os.getpid(), updated=time.time(),
             total=len(manifest), completed=complete, pending=[j['name'] for j in pending],
             active={str(g): record for g, (_, record) in active.items()},
             history=history, **extra))

    while pending or active:
        for gpu, (process, record) in list(active.items()):
            if process.poll() is None:
                continue
            record.update(returncode=process.returncode, finished=time.time())
            history.append(record)
            del active[gpu]
            if process.returncode:
                state('failed', failed=record)
                raise SystemExit(process.returncode)
            dump(folder / record['name'] / 'complete.json', record)
            complete.append(record['name'])
            print(json.dumps(dict(event='complete', name=record['name'], gpu=gpu)), flush=True)
        for gpu in gpus:
            if not pending:
                break
            if pending[0]['kind'] == 'safety' and not (BASE / 'engineering/safety_runtime_ready.json').exists():
                continue
            if gpu in active or (BASE / 'workers' / f'reserve_gpu{gpu}').exists() or not gpu_empty(gpu):
                continue
            job = pending.pop(0)
            work = folder / job['name']
            work.mkdir(parents=True, exist_ok=True)
            log = work / 'worker.log'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
            with log.open('a') as stream:
                process = subprocess.Popen(job['command'], cwd=ROOT, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            record = dict(**job, gpu=gpu, pid=process.pid, started=time.time(), log=str(log))
            active[gpu] = (process, record)
            dump(work / 'launch.json', record)
            print(json.dumps(dict(event='launch', name=job['name'], gpu=gpu, pid=process.pid)), flush=True)
        state('running')
        time.sleep(10)
    state('complete')
    print('NATIVE SCALE PILOT GENERATION COMPLETE', flush=True)


if __name__ == '__main__':
    main()
