"""Run eight exclusive GPU jobs for the fixed, single-seed alpha-1 preview."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import time

ROOT = Path('/home/hnyu/NeuroSep')
EXPERIMENT = ROOT / 'experiment/outputs/general_capability_str_20261109'
BASE = EXPERIMENT / 'capability/quick_alpha1_small'
CODE = ROOT / 'experiment/general_capability_str/quick_alpha1_small.py'
PYTHON = '/home/hnyu/miniconda3/bin/python'
BENCHMARKS = ('mmlu', 'gsm8k', 'ifeval')


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def make_jobs():
    protocol = read(BASE / 'protocol.json')
    all_configs = protocol['fixed_configs']
    assert len(all_configs) == 24
    assert all(c['seed'] == 42 and c['alpha'] == (0 if c['method'] == 'off' else 1)
               for c in all_configs)
    jobs = []
    for model in ('gemma3_12b', 'llama31_8b', 'gemma3_4b'):
        for which in ('T', 'S'):
            groups = [('off', 'CAA'), ('SSV', 'OPIUM')] if model == 'gemma3_12b' else [('off', 'CAA', 'SSV', 'OPIUM')]
            for methods in groups:
                selected = [c for c in all_configs if c['model'] == model and c['which'] == which
                            and c['method'] in methods]
                assert len(selected) == len(methods)
                jobs.append(dict(name=f'{model}_{which}_42_' + '_'.join(methods),
                                 model=model, which=which, seed=42, methods=list(methods),
                                 control_ids=[c['control_id'] for c in selected], status='pending',
                                 cmd=[PYTHON, str(CODE), '--model', model, '--which', which,
                                      '--seed', '42', '--methods', ','.join(methods),
                                      '--benchmarks', ','.join(BENCHMARKS)],
                                 outputs=[str(BASE / 'per_example' / b / model / c['control_id'] / 'complete.json')
                                          for b in BENCHMARKS for c in selected]))
    assert len(jobs) == 8
    outputs = [p for j in jobs for p in j['outputs']]
    assert len(outputs) == len(set(outputs)) == 72
    return jobs


def free_devices():
    data = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    return [int(parts[0]) for line in data.splitlines()
            if len(parts := [x.strip() for x in line.split(',')]) == 3
            and int(parts[1]) < 2048 and int(parts[2]) < 5]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    jobs = make_jobs()
    if args.check_only:
        print(json.dumps(dict(job_count=8, expected_files=72, expected_predictions=5136,
                              jobs=jobs), indent=2))
        return
    handle = (BASE / 'scheduler.lock').open('a')
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = BASE / 'scheduler_state.json'
    if state_path.exists():
        old = {r['name']: r for r in read(state_path)['jobs']}
        for job in jobs:
            previous = old[job['name']]
            assert all(job[k] == previous[k] for k in ('cmd', 'outputs', 'control_ids'))
            job.update(previous)
            if job['status'] == 'failed' and args.retry_failed:
                job['previous_failure'] = {k: job.get(k) for k in ('pid', 'gpu', 'exit_code', 'finished')}
                job['status'] = 'pending'
    models = read(EXPERIMENT / 'models.json')
    children = {}
    while True:
        for job in jobs:
            done = all(Path(p).exists() for p in job['outputs'])
            if job['status'] == 'running':
                proc = children.get(job['name'])
                if proc is not None:
                    code = proc.poll()
                    if code is None:
                        continue
                    job['exit_code'] = code
                    children.pop(job['name'])
                elif alive(job['pid']):
                    continue
                job.update(status='complete' if done and job.get('exit_code', 0) == 0 else 'failed',
                           finished=time.time())
                print(json.dumps({k: job.get(k) for k in ('name', 'status', 'gpu', 'exit_code')}), flush=True)
            elif done:
                job['status'] = 'complete'
        waiting = [j for j in jobs if j['status'] == 'pending']
        if waiting:
            occupied = {j['gpu'] for j in jobs if j['status'] == 'running'}
            free = [gpu for gpu in free_devices() if gpu not in occupied]
            for job, gpu in zip(waiting, free):
                env = os.environ.copy()
                env.update(models[job['model']].get('env', {}))
                env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                           OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false')
                log = BASE / 'logs' / (job['name'] + '.log')
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open('a') as stream:
                    proc = subprocess.Popen(job['cmd'], cwd=ROOT, env=env,
                                            stdout=stream, stderr=subprocess.STDOUT)
                children[job['name']] = proc
                job.update(status='running', pid=proc.pid, gpu=gpu, started=time.time(), log=str(log))
                print(json.dumps({k: job[k] for k in ('name', 'status', 'gpu', 'pid')}), flush=True)
        dump(state_path, dict(updated=time.time(), jobs=jobs))
        if all(j['status'] == 'complete' for j in jobs):
            print('ALL ALPHA-1 SMALL-TEST EVALUATIONS COMPLETE', flush=True)
            return
        if not any(j['status'] in ('pending', 'running') for j in jobs):
            raise RuntimeError('Incomplete evaluation; inspect failed job logs')
        time.sleep(5)


if __name__ == '__main__':
    main()
