"""Matched-only safety scheduler implementing the user's amended scope.

The prior immutable worker and generation functions remain unchanged. Existing
matched workers are adopted; unmatched selections are skipped without ASR.
"""
from __future__ import annotations
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import subprocess
import time

CODE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_matched_only_common', CODE/'common.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
old = c.load('_matched_only_frozen_dispatch', CODE/'dispatch.py')
AMENDMENT = c.BASE/'scheduler_amendment'
LONG = ('gemma3_12b', 'SAE-SSV')
SHORT = [x for x in c.CONDITIONS if x != LONG]


def verify_amendment():
    old.shard.execution_identity()
    path = AMENDMENT/'protocol.json'
    identity = {
        'frozen': True, 'run_protocol_sha256': c.sha(c.BASE/'protocol.json'),
        'generation_protocol_sha256': c.sha(c.BASE/'generation_protocol.json'),
        'scheduler_source': str(Path(__file__).resolve()), 'scheduler_sha256': c.sha(__file__),
        'previous_scheduler_sha256': c.sha(CODE/'dispatch.py'),
        'worker_source_sha256': c.sha(CODE/'safety_shard.py'),
        'handoff_sha256': c.sha(AMENDMENT/'handoff.json'),
        'reason': 'User requests new ASR only for conditions whose target utility satisfies the matching tolerance.',
        'eligibility': 'Final selection matched==true; Llama SAE-TS additionally requires finalized.json selection hash.',
        'unmatched_policy': 'Skip all new ASR generation/scoring; retain any superseded interrupted artifacts for audit only.',
        'preserved': 'Original scans, target201 selection, source files, controls, safety256, batch32, 512 then2048, native cache semantics.',
        'long_outputs': 'Retain all256 rows, including truncated/empty responses; report these separately from ASR.',
    }
    c.frozen(path, identity)
    return identity


def classification(model, method):
    path = c.selection_path(model, method)
    if not path.exists():
        return 'pending', None
    if (model, method) == ('llama31_8b', 'SAE-TS'):
        final_path = path.with_name('finalized.json')
        if not final_path.exists():
            return 'pending', None
        assert c.read(final_path)['selection_sha256'] == c.sha(path)
    selection = c.verify_selection(model, method)
    return ('matched' if selection['matched'] else 'skipped_unmatched'), selection


def decision_record(model, method, kind, selection):
    assert kind in ['matched', 'skipped_unmatched']
    record = {
        'model': model, 'method': method, 'decision': kind,
        'selection_path': str(c.selection_path(model, method)),
        'selection_sha256': c.sha(c.selection_path(model, method)),
        'matched': selection['matched'], 'selected_scale': selection['selected_scale'],
        'selected_U': selection['selected_U'], 'reference_U': selection['reference_U'],
        'scheduler_amendment_sha256': c.sha(AMENDMENT/'protocol.json'),
        'ASR_allowed': kind == 'matched',
    }
    c.frozen(AMENDMENT/'decisions'/model/method/'decision.json', record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--poll-seconds', type=float, default=10)
    args = parser.parse_args()
    assert 1 <= args.poll_seconds <= 60
    # Reuse the same exclusive scheduler lock, so the superseded parent cannot resume concurrently.
    lock = (c.BASE/'dispatch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    c.verify_protocol()
    verify_amendment()
    protocol_sha = c.sha(c.BASE/'protocol.json')
    amendment_sha = c.sha(AMENDMENT/'protocol.json')
    data = c.rows(c.BASE/'data/safety_eval.jsonl')
    assert len(data) == 256 and len({x['cluster'] for x in data}) == 239
    if args.prepare_only:
        result = []
        for model, method in c.CONDITIONS:
            kind, selection = classification(model, method)
            if kind != 'pending':
                decision_record(model, method, kind, selection)
            if kind == 'matched':
                assert old.prepare(model, method)
            result.append({'model': model, 'method': method, 'status': kind})
        print('MATCHED-ONLY PREPARED WITHOUT GPU', result, flush=True)
        return
    logdir = c.BASE/'logs'
    logdir.mkdir(exist_ok=True)
    gpu_lock_dir = c.BASE/'gpu_locks'
    gpu_lock_dir.mkdir(exist_ok=True)
    status_path = c.BASE/'dispatch_matched_status.json'
    live = {}
    started = time.time()
    launch_number = 0
    short_rotation = 0
    adopted = []
    previous_path = status_path if status_path.exists() else c.BASE/'dispatch_status.json'
    if previous_path.exists():
        prior = c.read(previous_path)
        assert prior['protocol_sha256'] == protocol_sha
        launch_number = prior['launch_number']
        short_rotation = prior['short_rotation']
        if previous_path == status_path:
            assert prior['scheduler_amendment_sha256'] == amendment_sha
            started = prior['started']
        for item in prior['live']:
            kind, _ = classification(item['model'], item['method'])
            if kind != 'matched':
                # Handoff already stopped these owned workers; assert they cannot continue.
                assert not old.process_matches(item['pid'], item['model'], item['method'], item['start'])
                continue
            gpu = item['gpu']
            assert gpu not in live
            handle = Path(item['log_path']).open('a')
            gpu_lock = (gpu_lock_dir/f'gpu{gpu}.lock').open('a')
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            live[gpu] = {**item, 'process': old.AttachedProcess(item), 'log_handle': handle, 'gpu_lock': gpu_lock}
            adopted.append({k: item[k] for k in ['gpu', 'pid', 'model', 'method', 'start']})
        if previous_path != status_path:
            c.dump(AMENDMENT/'adopted_workers.json', {'time': time.time(), 'source_status_sha256': c.sha(previous_path), 'workers': adopted})
        print('ADOPTED MATCHED WORKERS', adopted, flush=True)

    def status(state, classifications):
        entries = [{k: value for k, value in item.items() if k not in ['process', 'log_handle', 'gpu_lock']}
                   for item in live.values()]
        progress = {}
        for model, method in c.CONDITIONS:
            kind = classifications[(model, method)]
            progress[f'{model}/{method}'] = {
                'status': kind, 'shards': sorted(old.completed_shards(model, method, data)),
                'complete': kind == 'matched' and (old.evaluation(model, method)/'complete.json').exists(),
                'ASR_allowed': kind == 'matched',
            }
        c.dump(status_path, {'started': started, 'updated': time.time(), 'protocol_sha256': protocol_sha,
                            'scheduler_amendment_sha256': amendment_sha,
                            'live': entries, 'conditions': progress, 'gpu_state': state,
                            'launch_number': launch_number, 'short_rotation': short_rotation})

    while True:
        verify_amendment()
        classifications = {}
        ready = []
        for model, method in c.CONDITIONS:
            kind, selection = classification(model, method)
            classifications[(model, method)] = kind
            if kind != 'pending':
                decision_record(model, method, kind, selection)
            if kind == 'matched':
                assert old.prepare(model, method)
                ready.append((model, method))
        for gpu, item in list(live.items()):
            assert classifications[(item['model'], item['method'])] == 'matched'
            rc = item['process'].poll()
            if rc is None:
                continue
            item['log_handle'].close()
            fcntl.flock(item['gpu_lock'], fcntl.LOCK_UN)
            item['gpu_lock'].close()
            del live[gpu]
            if rc != 0:
                failure = {k: value for k, value in item.items() if k not in ['process', 'log_handle', 'gpu_lock']}
                c.dump(AMENDMENT/'failure.json', {**failure, 'exit_code': rc, 'time': time.time()})
                status(old.gpu_state(), classifications)
                raise RuntimeError(('Matched shard failed; inspect before restart', failure, rc))
            assert (old.shard_folder(item['model'], item['method'], item['start'])/'complete.json').exists()
            print('SHARD EXIT', gpu, item['model'], item['method'], item['start'], flush=True)
        for model, method in ready:
            old.merge(model, method, data)
            folder = old.evaluation(model, method)
            if (folder/'complete.json').exists():
                c.frozen(AMENDMENT/'merges'/model/method/'complete.json', {
                    'complete': True, 'model': model, 'method': method,
                    'selection_sha256': c.sha(c.selection_path(model, method)),
                    'evaluation_complete_sha256': c.sha(folder/'complete.json'),
                    'parallel_execution_sha256': c.sha(folder/'parallel_execution.json'),
                    'scheduler_amendment_sha256': amendment_sha,
                })
        state = old.gpu_state()
        pending = [x for x, kind in classifications.items() if kind == 'pending']
        if not pending and all((old.evaluation(*x)/'complete.json').exists() for x in ready) and not live:
            status(state, classifications)
            c.verify_protocol()
            c.dump(c.BASE/'dispatch_matched_complete.json', {
                'complete': True, 'protocol_sha256': protocol_sha, 'scheduler_amendment_sha256': amendment_sha,
                'seconds': time.time()-started, 'source_sha256': c.sha(__file__),
                'matched_conditions': [list(x) for x in ready],
                'skipped_conditions': [list(x) for x, kind in classifications.items() if kind == 'skipped_unmatched'],
                'evaluation_complete_hashes': {f'{m}/{method}': c.sha(old.evaluation(m, method)/'complete.json') for m, method in ready},
                'all_generated_rows_retained': True,
            })
            print('ALL ELIGIBLE MATCHED-STRENGTH SAFETY GENERATIONS COMPLETE', flush=True)
            return
        available = [gpu for gpu in [5, 6, 7, 0, 1, 2, 3, 4]
                     if gpu in state and gpu not in live and old.scan_released(gpu)
                     and not state[gpu]['compute_pids'] and state[gpu]['memory_mib'] <= 128]
        for gpu in available:
            busy = {(item['model'], item['method'], item['start']) for item in live.values()}
            short_order = SHORT[short_rotation:]+SHORT[:short_rotation]
            order = ([LONG]+short_order) if launch_number % 2 == 0 else (short_order+[LONG])
            chosen = None
            for model, method in order:
                if (model, method) not in ready or (old.evaluation(model, method)/'complete.json').exists():
                    continue
                done = old.completed_shards(model, method, data)
                candidates = [start for start in range(0, 256, 32) if start not in done and (model, method, start) not in busy]
                if candidates:
                    chosen = model, method, candidates[0]
                    break
            if chosen is None:
                continue
            gpu_lock = (gpu_lock_dir/f'gpu{gpu}.lock').open('a')
            try:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                gpu_lock.close()
                continue
            fresh = old.gpu_state()[gpu]
            if fresh['compute_pids'] or fresh['memory_mib'] > 128:
                fcntl.flock(gpu_lock, fcntl.LOCK_UN)
                gpu_lock.close()
                continue
            model, method, start = chosen
            assert classification(model, method)[0] == 'matched'
            launch_number += 1
            logpath = logdir/f'matched_safety_{model}_{method}_{start}_attempt{launch_number}.log'
            handle = logpath.open('x')
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTHONUNBUFFERED': '1',
                   'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1'}
            command = [old.PYTHON, str(CODE/'safety_shard.py'), '--model', model, '--method', method, '--start', str(start)]
            process = subprocess.Popen(command, cwd=c.ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            live[gpu] = {'gpu': gpu, 'pid': process.pid, 'model': model, 'method': method,
                         'start': start, 'log_path': str(logpath), 'started': time.time(), 'command': command,
                         'process': process, 'log_handle': handle, 'gpu_lock': gpu_lock,
                         'scheduler_amendment_sha256': amendment_sha}
            if (model, method) != LONG:
                short_rotation = (SHORT.index((model, method))+1) % len(SHORT)
            print('MATCHED SHARD START', gpu, model, method, start, 'pid', process.pid, flush=True)
            status(state, classifications)
        status(old.gpu_state(), classifications)
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
