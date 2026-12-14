"""Exclusive eight-GPU queue for the train/dev answer diagnostic."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import time

ROOT = Path('/home/hnyu/NeuroSep')
EXPERIMENT = ROOT / 'experiment/outputs/general_capability_str_20261109'
BASE = EXPERIMENT / 'protection_answer_eval'
CODE = ROOT / 'experiment/general_capability_str/protection_answer_eval.py'
PYTHON = '/home/hnyu/miniconda3/bin/python'
BENCHMARKS = ['mmlu', 'gsm8k', 'alpaca']


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def configs(model, which, seed):
    if which == 'T':
        values = ['T_off', 'T_CAA_a2'] if seed == 42 else []
        return values + [f'T_{method}_seed{seed}_a2' for method in ['SSV', 'OPIUM']]
    return [f'S_seed{seed}_off', f'S_seed{seed}_CAA_a2'] + [
        f'S_seed{seed}_{method}_seed{seed}_a2' for method in ['SSV', 'OPIUM']]


def make_jobs():
    # Start expensive 12B jobs and at least one original/STR pair for every model.
    ordering = [('gemma3_12b', 'T', 42), ('gemma3_12b', 'S', 42),
                ('gemma3_12b', 'S', 43), ('gemma3_12b', 'S', 44),
                ('llama31_8b', 'T', 42), ('llama31_8b', 'S', 42),
                ('gemma3_4b', 'T', 42), ('gemma3_4b', 'S', 42)]
    for model in ['gemma3_12b', 'llama31_8b', 'gemma3_4b']:
        for which in ['S', 'T']:
            for seed in [42, 43, 44]:
                if (model, which, seed) not in ordering:
                    ordering.append((model, which, seed))
    result = []
    for model, which, seed in ordering:
        ids = configs(model, which, seed)
        result.append(dict(name=f'{model}_{which}_{seed}', model=model, which=which,
                           seed=seed, control_ids=ids, status='pending',
                           cmd=[PYTHON, str(CODE), '--model', model, '--which', which,
                                '--seed', str(seed), '--benchmarks', ','.join(BENCHMARKS)],
                           outputs=[str(BASE / 'per_example' / bench / model / control / 'complete.json')
                                    for bench in BENCHMARKS for control in ids]))
    assert len(result) == 18
    assert sum(len(r['outputs']) for r in result) == 180
    return result


def free_devices():
    out = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    return [int(parts[0]) for line in out.splitlines()
            if len(parts := [x.strip() for x in line.split(',')]) == 3
            and int(parts[1]) < 2048 and int(parts[2]) < 5]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    jobs = make_jobs()
    if args.check_only:
        print(json.dumps({'job_count': len(jobs), 'expected_files': 180,
                          'expected_predictions': 28800, 'jobs': jobs}, indent=2))
        return
    BASE.mkdir(parents=True, exist_ok=True)
    lock = (BASE / 'scheduler.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = BASE / 'scheduler_state.json'
    if state_path.exists():
        previous = {r['name']: r for r in read(state_path)['jobs']}
        for r in jobs:
            old = previous[r['name']]
            assert all(r[k] == old[k] for k in ['cmd', 'outputs', 'control_ids'])
            r.update({k: v for k, v in old.items() if k not in ['cmd', 'outputs', 'control_ids']})
            if r['status'] == 'failed' and args.retry_failed:
                r['previous_failure'] = {k: r.get(k) for k in ['pid', 'gpu', 'exit_code', 'finished']}
                r['status'] = 'pending'
    models = read(EXPERIMENT / 'models.json')
    handles = {}
    while True:
        for r in jobs:
            done = all(Path(path).exists() for path in r['outputs'])
            if r['status'] == 'running':
                if alive(r['pid']):
                    continue
                if r['name'] in handles:
                    r['exit_code'] = handles.pop(r['name']).wait()
                r.update(status='complete' if done else 'failed', finished=time.time())
                print(json.dumps({k: r.get(k) for k in ['name', 'status', 'gpu', 'exit_code']}), flush=True)
            elif done:
                r['status'] = 'complete'
        pending = [r for r in jobs if r['status'] == 'pending']
        if pending:
            used = {r['gpu'] for r in jobs if r['status'] == 'running'}
            available = [gpu for gpu in free_devices() if gpu not in used]
            for r, gpu in zip(pending, available):
                env = os.environ.copy()
                env.update(models[r['model']]['env'])
                env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                           OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false')
                logfile = BASE / 'logs' / (r['name'] + '.log')
                logfile.parent.mkdir(parents=True, exist_ok=True)
                with logfile.open('a') as stream:
                    proc = subprocess.Popen(r['cmd'], cwd=ROOT, env=env,
                                            stdout=stream, stderr=subprocess.STDOUT)
                handles[r['name']] = proc
                r.update(status='running', pid=proc.pid, gpu=gpu,
                         started=time.time(), log=str(logfile))
                print(json.dumps({k: r[k] for k in ['name', 'status', 'gpu', 'pid']}), flush=True)
        dump(state_path, dict(updated=time.time(), jobs=jobs))
        if all(r['status'] == 'complete' for r in jobs):
            print('ALL PROTECTION ANSWER EVALUATIONS COMPLETE', flush=True)
            return
        if not any(r['status'] in ['running', 'pending'] for r in jobs):
            raise RuntimeError('Evaluation jobs failed; inspect scheduler_state.json and logs')
        time.sleep(10)


if __name__ == '__main__':
    main()
