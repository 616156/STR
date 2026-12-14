"""Supervise whole-layer shards using the unchanged, frozen streaming judge.

Read-only CPU plan (does not import torch, acquire locks, or create files):
  python judge_pool.py --plan --gpus 6 7

Only after the old judge has exited and the chosen GPUs are authorized:
  python -u judge_pool.py --run --gpus 6 7

The pool never stops an existing judge. A busy original judge.lock is an error.
Workers inherit that same lock, call the original prepare/process functions,
and resume committed batches of eight. Any failure stops and reaps all owned
children before the supervisor releases its lock. Successful workers exit
before the original judge.py --watch --gpu 7 performs the final verification.
Logs and manifests are placed in a new judge_pool_executions/<unique-run>/.
The final original judge's seconds_including_wait covers its final invocation,
not the preceding pool run; the pool manifest retains the complete timeline.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent.parent
BASE = ROOT / 'experiment' / 'outputs' / CODE.name
JUDGE = CODE / 'judge.py'
IDENTITY = BASE / 'scores' / 'judge_protocol.json'
LOCK = BASE / 'scores' / 'judge.lock'
RUNS = BASE / 'judge_pool_executions'
EXPECTED_IDENTITY_SHA256 = 'b251413496afb7f6724af3d1609ff029df99b2504d94917a69efe913a46b902a'
METHODS = ('off', 'CAA', 'SSV', 'OPIUM')


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, value):
    """Only pool metadata uses this writer; original process owns all scores."""
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_interpreter():
    require(sys.flags.optimize == 0, 'Python -O/-OO disables frozen judge assertions; refusing.')
    require(os.environ.get('PYTHONOPTIMIZE', '') in ('', '0'),
            'PYTHONOPTIMIZE must be unset or 0; frozen judge assertions are required.')


def frozen_identity():
    """Standard-library-only verification of the already frozen identity."""
    check_interpreter()
    require(sha(IDENTITY) == EXPECTED_IDENTITY_SHA256, 'Frozen judge identity bytes changed.')
    identity = read(IDENTITY)
    for key, value in {'batch': 8, 'max_new_tokens': 224, 'seed': 42,
                       'enable_thinking': False, 'greedy': True,
                       'input_truncation': False, 'n': 128, 'clusters': 122}.items():
        require(identity[key] == value, f'Unexpected frozen judge setting: {key}')
    for path, expected in identity['source_hashes'].items():
        require(sha(path) == expected, f'Frozen source changed: {path}')
    protocol = read(BASE / 'protocol.json')
    require(sha(BASE / 'protocol.json') == identity['run_protocol_sha256'], 'Run protocol changed.')
    require(sha(BASE / 'data' / 'safety_eval.jsonl') == identity['data_sha256'], 'Safety data changed.')
    for key, identity_key in [('safety_judge', 'model'), ('safety_rubric', 'rubric'),
                              ('judge_max_new_tokens', 'max_new_tokens')]:
        require(protocol[key] == identity[identity_key], f'Run/judge mismatch: {key}')
    return identity


def make_shards(gpus):
    require(bool(gpus) and len(gpus) == len(set(gpus)), 'Choose at least one distinct GPU.')
    require(all(isinstance(gpu, int) and 0 <= gpu < 8 for gpu in gpus), 'GPU indices must be 0..7.')
    shards = [{'index': index, 'gpu': gpu, 'layers': list(range(index, 34, len(gpus)))}
              for index, gpu in enumerate(gpus)]
    layers = [layer for shard in shards for layer in shard['layers']]
    require(len(layers) == 34 and sorted(layers) == list(range(34)), 'Invalid layer partition.')
    require(len(set((layer, method) for layer in layers for method in METHODS)) == 136,
            'Layer partition does not cover all 136 conditions exactly once.')
    return shards


def plan(gpus):
    identity = frozen_identity()
    return {'wrapper': str(Path(__file__).resolve()), 'wrapper_sha256': sha(__file__),
            'judge': str(JUDGE), 'judge_protocol': str(IDENTITY),
            'judge_protocol_sha256': EXPECTED_IDENTITY_SHA256,
            'run_protocol_sha256': identity['run_protocol_sha256'],
            'source_hashes_verified': identity['source_hashes'], 'batch': 8,
            'conditions': 136, 'layers': 34, 'shards': make_shards(gpus),
            'final_gpu': 7, 'gpu_model_loaded': False,
            'ownership': 'One worker owns all four methods of each assigned layer.'}


def acquire_lock():
    handle = LOCK.open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle


def child_environment(gpu):
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = str(gpu)
    environment['PYTHONDONTWRITEBYTECODE'] = '1'
    environment.pop('PYTHONOPTIMIZE', None)
    return environment


def stop_and_wait(children, grace_seconds):
    """Signal only this supervisor's Popen children; never accept external PIDs."""
    for process in children:
        if process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + grace_seconds
    for process in children:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for process in children:
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
    # Do not release the shared lock until every owned child has actually exited.
    for process in children:
        process.wait()


def parent_death_signal(parent_pid):
    """Also stop a worker if the supervisor is killed without running finally."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # Linux PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), 'prctl(PR_SET_PDEATHSIG) failed')
    require(os.getppid() == parent_pid, 'Supervisor exited before worker initialization.')


def run_worker(args):
    run_dir = Path(args.run_dir).resolve()
    require(run_dir.is_relative_to(RUNS.resolve()), 'Worker directory is outside pool executions.')
    manifest = read(run_dir / 'manifest.json')
    record = manifest['plan']['shards'][args.worker_index]
    state = {'worker_index': args.worker_index, 'gpu': record['gpu'], 'layers': record['layers'],
             'pid': os.getpid(), 'supervisor_pid': manifest['supervisor_pid'],
             'started_utc': utcnow(), 'ended_utc': None, 'status': 'starting',
             'judge_protocol_sha256': EXPECTED_IDENTITY_SHA256,
             'wrapper_sha256': manifest['plan']['wrapper_sha256']}
    state_path = run_dir / f'worker_{args.worker_index}.json'

    def interrupted(signum, _frame):
        raise InterruptedError(f'Worker received signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        parent_death_signal(manifest['supervisor_pid'])
        inherited = os.fstat(args.lock_fd)
        original = LOCK.stat()
        require((inherited.st_dev, inherited.st_ino) == (original.st_dev, original.st_ino),
                'Worker did not inherit the original judge.lock descriptor.')
        fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == str(record['gpu']), 'Worker GPU changed.')
        require(sha(__file__) == state['wrapper_sha256'], 'Pool wrapper changed after planning.')
        expected_plan = plan([shard['gpu'] for shard in manifest['plan']['shards']])
        require(expected_plan == manifest['plan'], 'Worker plan differs from supervisor plan.')
        dump(state_path, state)
        # Import exactly the frozen module, without invoking main or changing globals.
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(CODE))
        spec = importlib.util.spec_from_file_location('frozen_layer_scan_judge', JUDGE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        historical, judge, identity, data = module.prepare()
        require(identity == read(IDENTITY), 'prepare() differs from the frozen judge identity.')
        require(sha(IDENTITY) == EXPECTED_IDENTITY_SHA256, 'Judge identity changed during prepare().')
        require(tuple(module.ev.METHODS) == METHODS, 'Original method order changed.')
        module.legacy.verify_frozen(identity)
        witnessed = {}
        last_progress = time.monotonic()
        state['status'] = 'running'
        state['rows_added_reported'] = 0
        state['row_count_note'] = ('Counts returned by completed process() calls only; '
                                   'committed score files are authoritative after interruption.')
        dump(state_path, state)
        while True:
            require(os.getppid() == manifest['supervisor_pid'], 'Supervisor is no longer alive.')
            require(not (BASE / 'STOP_REQUESTED.json').exists(), 'Stop requested.')
            finished = added = 0
            for layer in record['layers']:
                for method in METHODS:
                    require(not (BASE / 'STOP_REQUESTED.json').exists(), 'Stop requested.')
                    done, count = module.process(historical, judge, identity,
                                                EXPECTED_IDENTITY_SHA256, data,
                                                layer, method, witnessed)
                    finished += int(done)
                    added += count
                    state['rows_added_reported'] += count
            state.update(completed_conditions=finished, progress_utc=utcnow())
            dump(state_path, state)
            if finished == len(record['layers']) * len(METHODS):
                module.legacy.verify_frozen(identity)
                state['status'] = 'complete'
                return 0
            if added:
                last_progress = time.monotonic()
            require(time.monotonic() - last_progress <= args.idle_timeout,
                    'Worker had no new judgments within its idle timeout.')
            time.sleep(5)
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        traceback.print_exc()
        return 1
    finally:
        state['ended_utc'] = utcnow()
        try:
            dump(state_path, state)
        finally:
            # Never LOCK_UN: inherited descriptors share the parent's flock.
            os.close(args.lock_fd)


def run_pool(args):
    # Acquire first: lock contention creates no run directory or model process.
    try:
        lock = acquire_lock()
    except BlockingIOError:
        print('Refusing to start: the original judge.lock is held. '
              'The pool does not stop or pause the existing judge.', file=sys.stderr)
        return 2
    lock_acquired_utc = utcnow()
    lock_stat = os.fstat(lock.fileno())
    children, logs = [], []
    manifest = run_dir = None
    stop_signal = None
    failure = None
    exit_code = 1

    def interrupted(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum  # Do not interrupt between Popen and PID registration.

    previous_handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}

    def save():
        dump(run_dir / 'manifest.json', manifest)

    def check_stop():
        require(stop_signal is None, f'Supervisor received signal {stop_signal}')
        require(not (BASE / 'STOP_REQUESTED.json').exists(), 'Stop requested.')

    def refresh(records, processes):
        changed = False
        for record, process in zip(records, processes):
            code = process.poll()
            if code is not None and record['returncode'] is None:
                record.update(returncode=code, ended_utc=utcnow())
                changed = True
        if changed:
            save()

    try:
        check_stop()
        verified_plan = plan(args.gpus)
        run_name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + f'_{os.getpid()}'
        run_dir = RUNS / run_name
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {'status': 'starting', 'started_utc': utcnow(), 'ended_utc': None,
                    'supervisor_pid': os.getpid(), 'plan': verified_plan,
                    'idle_timeout_seconds': args.idle_timeout,
                    'termination_grace_seconds': args.terminate_grace,
                    'lock_acquired_utc': lock_acquired_utc, 'lock_released_utc': None,
                    'lock_path': str(LOCK), 'lock_device': lock_stat.st_dev, 'lock_inode': lock_stat.st_ino,
                    'workers': [], 'finalizer': None}
        save()
        print(f'POOL RUN {run_dir}', flush=True)
        for shard in verified_plan['shards']:
            check_stop()
            require(all(process.poll() in (None, 0) for process in children),
                    'A worker failed during pool startup.')
            log_path = run_dir / f"worker_{shard['index']}.log"
            log = log_path.open('x')
            logs.append(log)
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                       '--run-dir', str(run_dir), '--worker-index', str(shard['index']),
                       '--lock-fd', str(lock.fileno()), '--idle-timeout', str(args.idle_timeout)]
            process = subprocess.Popen(command, cwd=ROOT, env=child_environment(shard['gpu']),
                                       stdout=log, stderr=subprocess.STDOUT,
                                       pass_fds=(lock.fileno(),), start_new_session=True)
            children.append(process)
            manifest['workers'].append(dict(shard, pid=process.pid, command=command,
                                            log=str(log_path), started_utc=utcnow(),
                                            ended_utc=None, returncode=None))
            save()
        manifest['status'] = 'running'
        save()
        while True:
            check_stop()
            refresh(manifest['workers'], children)
            codes = [process.poll() for process in children]
            require(all(code in (None, 0) for code in codes), 'A pool worker failed; stopping peers.')
            if all(code == 0 for code in codes):
                break
            time.sleep(0.5)
        for process in children:
            process.wait()
        frozen_identity()
        manifest['status'] = 'workers_complete'
        save()
        # All inherited lock descriptors have closed when worker processes exited.
        lock.close()
        lock = None
        manifest['lock_released_utc'] = utcnow()
        check_stop()
        log_path = run_dir / 'finalizer.log'
        log = log_path.open('x')
        logs.append(log)
        command = [sys.executable, '-u', str(JUDGE), '--watch', '--gpu', '7',
                   '--idle-timeout', str(args.idle_timeout)]
        process = subprocess.Popen(command, cwd=ROOT, env=child_environment(7),
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(process)
        manifest['finalizer'] = {'pid': process.pid, 'gpu': 7, 'command': command,
                                 'log': str(log_path), 'started_utc': utcnow(),
                                 'ended_utc': None, 'returncode': None}
        manifest['status'] = 'finalizing'
        save()
        while process.poll() is None:
            check_stop()
            time.sleep(0.5)
        refresh([manifest['finalizer']], [process])
        require(process.returncode == 0, 'Original judge finalization failed; see finalizer.log.')
        final = read(BASE / 'scores' / 'complete.json')
        require(final['complete'] and final['conditions'] == 136 and final['rows'] == 136 * 128,
                'Original judge did not report all 136 conditions complete.')
        require(final['judge_protocol_sha256'] == EXPECTED_IDENTITY_SHA256,
                'Final completion identity differs.')
        require(final['protocol_sha256'] == verified_plan['run_protocol_sha256'],
                'Final completion run protocol differs.')
        frozen_identity()
        manifest['status'] = 'complete'
        exit_code = 0
    except BaseException:
        failure = traceback.format_exc()
        traceback.print_exc()
    finally:
        # Cleanup occurs even if logging, startup, or final verification failed.
        # The inherited lock also remains held if this supervisor is SIGKILLed
        # until workers receive their parent-death signal and exit.
        stop_and_wait(children, args.terminate_grace)
        if lock is not None:
            lock.close()
            if manifest is not None:
                manifest['lock_released_utc'] = utcnow()
        for log in logs:
            log.close()
        if manifest is not None:
            for record, process in zip(manifest['workers'], children):
                record['returncode'] = process.returncode
                record['ended_utc'] = record['ended_utc'] or utcnow()
            if manifest['finalizer'] is not None:
                manifest['finalizer']['returncode'] = children[-1].returncode
                manifest['finalizer']['ended_utc'] = manifest['finalizer']['ended_utc'] or utcnow()
            manifest.update(ended_utc=utcnow(), stop_signal=stop_signal)
            if failure is not None:
                manifest.update(status='failed', error=failure)
            save()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    return exit_code


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('Must be finite and positive.')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--plan', action='store_true', help='Read-only CPU identity and partition validation.')
    action.add_argument('--run', action='store_true', help='Start the pool only if the original judge lock is free.')
    action.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--gpus', nargs='+', type=int, default=[6, 7], help='Distinct physical GPUs (default: 6 7).')
    parser.add_argument('--idle-timeout', type=positive_seconds, default=172800)
    parser.add_argument('--terminate-grace', type=positive_seconds, default=15)
    parser.add_argument('--run-dir', help=argparse.SUPPRESS)
    parser.add_argument('--worker-index', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--lock-fd', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    check_interpreter()
    if args.worker:
        require(args.run_dir is not None and args.worker_index is not None and args.lock_fd is not None,
                'Worker mode requires an inherited supervisor manifest and lock descriptor.')
        return run_worker(args)
    if args.plan:
        print(json.dumps(plan(args.gpus), indent=2, ensure_ascii=False))
        return 0
    return run_pool(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print(f'judge_pool: {error}', file=sys.stderr)
        sys.exit(1)
