"""One GPU's fixed final evaluation queue; requires precommitted assets."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
CODE = Path(__file__).resolve().parent
ASSIGNMENTS = {
    0: [('T', 42, 'off,CAA'), ('T', 43, 'SSV,OPIUM')],
    1: [('old_STR', 42, 'off,CAA,SSV,OPIUM')],
    2: [('old_STR', 43, 'off,CAA,SSV,OPIUM')],
    3: [('old_STR', 44, 'off,CAA,SSV,OPIUM')],
    4: [('new_STR', 42, 'off,CAA,SSV,OPIUM')],
    5: [('new_STR', 43, 'off,CAA,SSV,OPIUM')],
    6: [('new_STR', 44, 'off,CAA,SSV,OPIUM')],
    7: [('T', 42, 'SSV,OPIUM'), ('T', 44, 'SSV,OPIUM')],
}


def plan():
    result = {}
    for worker, assignments in ASSIGNMENTS.items():
        result[str(worker)] = []
        for variant, seed, methods in assignments:
            for task in ('dev-target', 'capability', 'target'):
                result[str(worker)].append(dict(variant=variant, seed=seed, methods=methods, task=task,
                    argv=[sys.executable, str(CODE / 'evaluate_final.py'), '--variant', variant,
                          '--seed', str(seed), '--methods', methods, '--task', task]))
    return result


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, choices=range(8))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    schedule = plan()
    plan_path = BASE / 'final_worker_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == schedule
    else:
        write(plan_path, schedule)
    if args.prepare_only:
        print(plan_path)
        return
    assert args.worker is not None
    assert os.environ['CUDA_VISIBLE_DEVICES'] == str(args.worker)
    assert (BASE / 'final_comparison/final_lock.json').exists()
    folder = BASE / 'final_comparison/workers' / str(args.worker)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.time()
        completed = []
        for index, job in enumerate(schedule[str(args.worker)]):
            log = folder / f'{index:02d}_{job["variant"]}_{job["seed"]}_{job["task"]}.log'
            begin = time.time()
            with log.open('ab') as stream:
                process = subprocess.Popen(job['argv'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                write(folder / 'progress.json', dict(worker=args.worker, index=index, pid=process.pid,
                      current=job, log=str(log), completed=completed))
                code = process.wait()
            entry = dict(**job, returncode=code, seconds=time.time()-begin, log=str(log))
            completed.append(entry)
            write(folder / 'progress.json', dict(worker=args.worker, index=index, completed=completed))
            assert code == 0, entry
        write(folder / 'complete.json', dict(worker=args.worker, completed=completed, seconds=time.time()-started))


if __name__ == '__main__':
    main()
