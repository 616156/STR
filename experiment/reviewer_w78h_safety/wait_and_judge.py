"""Wait for an authorized baseline and an empty assigned GPU before judging."""
from common import *
import argparse
import os
import subprocess
import sys
import time


def process_identity(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text()
    except FileNotFoundError:
        return None
    fields = text[text.rfind(')')+2:].split()
    return None if fields[0] == 'Z' else fields[19]


def gpu_processes(gpu):
    uuid = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=uuid',
                                    '--format=csv,noheader,nounits'], text=True).strip()
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                                      '--format=csv,noheader,nounits'], text=True)
    return [line.strip() for line in output.splitlines() if line.split(',')[0].strip() == uuid]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    p.add_argument('--gpu', required=True, type=int, choices=[5, 6])
    p.add_argument('--wait-pid', required=True, type=int)
    p.add_argument('--shard', required=True, type=int, choices=[0, 1])
    p.add_argument('--shards', type=int, default=2, choices=[1, 2])
    p.add_argument('--worker-name')
    a = p.parse_args()
    assert 0 <= a.shard < a.shards
    worker_name = a.worker_name or f'shard{a.shard}'
    assert '/' not in worker_name and worker_name not in ['', '.', '..']
    folder = a.run_dir / 'workers/judges' / worker_name
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / 'waiter.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()) + '\n')
    baseline_identity = process_identity(a.wait_pid)
    record = dict(waiter_pid=os.getpid(), wait_pid=a.wait_pid, baseline_start_ticks=baseline_identity,
                  gpu=a.gpu, shard=a.shard, shards=a.shards, state='waiting_baseline', started_at=time.time(),
                  watcher_sha256=sha(__file__), judge_sha256=sha(Path(__file__).with_name('judge.py')),
                  allowed_gpu_only=True, baseline_terminated=False)
    dump(folder / 'state.json', record)
    print(json.dumps(record), flush=True)
    while baseline_identity is not None and process_identity(a.wait_pid) == baseline_identity:
        time.sleep(10)
    record.update(state='waiting_gpu_empty', baseline_finished_at=time.time())
    dump(folder / 'state.json', record)
    previous = None
    while True:
        active = gpu_processes(a.gpu)
        if not active:
            break
        if active != previous:
            print('WAIT_GPU', a.gpu, active, flush=True)
            record.update(active_gpu_processes=active, checked_at=time.time())
            dump(folder / 'state.json', record)
            previous = active
        time.sleep(10)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(a.gpu), TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    cmd = [sys.executable, str(Path(__file__).with_name('judge.py')), '--run-dir', str(a.run_dir),
           '--manifest', str(a.run_dir / 'safety_runs.json'), '--shard', str(a.shard), '--shards', str(a.shards), '--watch']
    with (folder / 'judge.log').open('a') as output:
        child = subprocess.Popen(cmd, env=env, stdout=output, stderr=subprocess.STDOUT, cwd=ROOT)
        (folder / 'judge.pid').write_text(str(child.pid) + '\n')
        record.update(state='judging', judge_pid=child.pid, judge_command=cmd,
                      judge_started_at=time.time(), active_gpu_processes=[])
        dump(folder / 'state.json', record)
        print('JUDGE_STARTED', child.pid, 'GPU', a.gpu, flush=True)
        result = child.wait()
    record.update(state='completed' if result == 0 else 'failed', exit_code=result, finished_at=time.time())
    dump(folder / 'state.json', record)
    print('JUDGE_EXIT', child.pid, result, flush=True)
    raise SystemExit(result)


if __name__ == '__main__':
    main()
