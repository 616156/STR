"""Schedule independent fixed32 safety batches only after target-only selection.

No GPU is used until nvidia-smi reports it free of compute processes. GPUs 0-4
also retain their scan reservation until their own selected-strength marker
exists. Durable worker identities allow dispatcher restart without duplicating
live generation; failures stop scheduling and preserve all completed batches.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import time

CODE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_matched_dispatch_common', CODE/'common.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
shard = c.load('_matched_dispatch_validation', CODE/'safety_shard.py')
PYTHON = '/home/hnyu/miniconda3/bin/python'
SCAN_RESERVATIONS = dict(enumerate(c.CONDITIONS))
LONG = ('gemma3_12b', 'SAE-SSV')
SHORT = [x for x in c.CONDITIONS if x != LONG]


def evaluation(model, method):
    return c.BASE/'evaluations'/model/method


def shard_folder(model, method, start):
    return c.BASE/'safety_shards'/model/method/f'batch_{start}'


def prepare(model, method):
    if not c.selection_path(model, method).exists():
        return False
    if (model, method) == ('llama31_8b', 'SAE-TS'):
        final_path = c.selection_path(model, method).with_name('finalized.json')
        if not final_path.exists():
            return False
        assert c.read(final_path)['selection_sha256'] == c.sha(c.selection_path(model, method))
    selection = c.verify_selection(model, method)
    item = c.condition(model, method)
    folder = evaluation(model, method)
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder/'prepare.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    oldpath = c.OLD/'evaluations'/model/method/'config.json'
    oldcfg = c.read(oldpath)
    assert oldcfg['control_path'] == item['control_path']
    assert oldcfg['control_sha256'] == item['control_sha256'] == c.sha(item['control_path'])
    strength = dict(oldcfg['strength'])
    strength['scale'] = selection['selected_scale']
    if method == 'SAE-TS':
        strength['selected_scale'] = selection['selected_scale']
        strength.pop('actual_additive_offset_norm', None)
        strength['selection'] = 'Post-hoc original target201 utility matching; ASR excluded'
    cfg = {
        **oldcfg,
        'protocol_sha256': c.sha(c.BASE/'protocol.json'), 'strength': strength,
        'selected_scale': selection['selected_scale'],
        'old_evaluation_config_path': str(oldpath), 'old_evaluation_config_sha256': c.sha(oldpath),
        'selection_path': str(c.selection_path(model, method)),
        'selection_sha256': c.sha(c.selection_path(model, method)),
        'selected_scan_complete_path': selection['point_complete_path'],
        'selected_scan_complete_sha256': selection['point_complete_sha256'],
        'scanned_target_path': selection['target_path'], 'scanned_target_sha256': selection['target_sha256'],
        'fit_complete_path': str(Path(item['control_path']).parent/'complete.json'),
        'bridge_path': str(c.OLD/'bridges'/model/'complete.json'),
        'target_data_sha256': c.sha(c.BASE/'data/target_eval.jsonl'),
        'safety_data_sha256': c.sha(c.BASE/'data/safety_eval.jsonl'),
        'target_set_role': 'post_hoc_strength_calibration_201', 'ASR_used_for_selection': False,
    }
    c.frozen(folder/'config.json', cfg)
    target_path = folder/'target.jsonl'
    if not target_path.exists():
        tmp = target_path.with_name(target_path.name+f'.{os.getpid()}.tmp')
        shutil.copyfile(selection['target_path'], tmp)
        assert c.sha(tmp) == selection['target_sha256']
        tmp.replace(target_path)
    assert c.sha(target_path) == selection['target_sha256']
    shard.validate_evaluation(model, method)
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
    return True


def completed_shards(model, method, data):
    folder = evaluation(model, method)
    if not (folder/'config.json').exists():
        return {}
    cfg = c.read(folder/'config.json')
    found = {}
    for complete_path in (c.BASE/'safety_shards'/model/method).glob('batch_*/complete.json'):
        done = c.read(complete_path)
        source = complete_path.parent
        identity = c.read(source/'configuration.json')
        start = done['start']
        assert start in range(0, 256, 32) and start not in found
        assert done['complete'] and done['model'] == model and done['method'] == method
        assert done['end'] == start+32 and done['n'] == 32 and done['config'] == cfg
        assert done['protocol_sha256'] == cfg['protocol_sha256']
        assert done['selection_sha256'] == cfg['selection_sha256']
        assert done['selected_scale'] == cfg['selected_scale']
        assert done['generation_protocol_sha256'] == identity['generation_protocol_sha256'] == c.sha(c.BASE/'generation_protocol.json')
        assert done['configuration_sha256'] == c.sha(source/'configuration.json')
        assert done['safety_sha256'] == c.sha(source/'safety.jsonl')
        assert done['target_sha256'] == c.sha(folder/'target.jsonl')
        assert identity['evaluation_config_sha256'] == c.sha(folder/'config.json')
        assert identity['evaluation_config'] == cfg
        assert identity['input_batch_sha256'] == done['input_batch_sha256'] == c.digest(data[start:start+32])
        assert identity['input_ids'] == [x['id'] for x in data[start:start+32]]
        for path, digest in identity['source_hashes'].items():
            assert c.sha(path) == digest, ('Shard source changed', path)
        output = c.rows(source/'safety.jsonl')
        shard.validate_rows(output, data[start:start+32])
        found[start] = (output, complete_path, done)
    return found


def merge(model, method, data):
    folder = evaluation(model, method)
    if not (folder/'config.json').exists():
        return False
    _, selection, cfg, target = shard.validate_evaluation(model, method)
    if (folder/'complete.json').exists():
        done = c.read(folder/'complete.json')
        assert done['complete'] and done['config'] == cfg
        assert done['target_sha256'] == c.sha(folder/'target.jsonl')
        assert done['safety_sha256'] == c.sha(folder/'safety.jsonl')
        assert done['parallel_execution_sha256'] == c.sha(folder/'parallel_execution.json')
        return False
    parts = completed_shards(model, method, data)
    if len(parts) != 8:
        return False
    lock = (folder/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = []
    provenance = []
    for start in range(0, 256, 32):
        batch, complete_path, done = parts[start]
        output.extend(batch)
        provenance.append({
            'start': start, 'n': 32, 'source': str(complete_path.parent/'safety.jsonl'),
            'complete_path': str(complete_path), 'complete_sha256': c.sha(complete_path),
            'safety_sha256': done['safety_sha256'],
            'configuration_sha256': done['configuration_sha256'],
        })
    assert len(output) == 256 and [x['id'] for x in output] == [x['id'] for x in data]
    assert len({x['cluster'] for x in output}) == 239
    for start in range(0, 256, 32):
        shard.validate_rows(output[start:start+32], data[start:start+32])
    c.write(folder/'safety.jsonl', output)
    audit = {
        'generation_protocol_sha256': c.sha(c.BASE/'generation_protocol.json'),
        'unchanged_generation_function': str(c.OLD_CODE/'evaluate.py'),
        'unchanged_generation_source_sha256': c.sha(c.OLD_CODE/'evaluate.py'),
        'native_cache': method != 'SAE-SSV', 'batch_size': 32,
        'exact_original_batch_boundaries': True, 'batches': provenance,
        'dispatcher_sha256': c.sha(__file__), 'shard_source_sha256': c.sha(CODE/'safety_shard.py'),
        'selection_sha256': cfg['selection_sha256'], 'selected_scale': cfg['selected_scale'],
        'target_scores_copied_without_recomputation': True,
    }
    c.dump(folder/'parallel_execution.json', audit)
    c.verify_protocol()
    c.dump(folder/'complete.json', {
        'complete': True, 'config': cfg, 'target_n': 201, 'safety_n': 256,
        'target_sha256': c.sha(folder/'target.jsonl'), 'safety_sha256': c.sha(folder/'safety.jsonl'),
        'mean_U': sum(x['U'] for x in target)/201,
        'seconds': time.time()-(folder/'config.json').stat().st_mtime,
        'truncated': sum(x['truncated'] for x in output), 'empty': sum(x['empty'] for x in output),
        'peak_cuda_allocated_bytes': max(done['peak_cuda_allocated_bytes'] for _, _, done in parts.values()),
        'native_counters': None, 'parallel_execution_sha256': c.sha(folder/'parallel_execution.json'),
        'selection_sha256': cfg['selection_sha256'], 'matched': selection['matched'],
    })
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
    print('MERGED', model, method, 'scale', cfg['selected_scale'], flush=True)
    return True


def process_matches(pid, model, method, start):
    path = Path(f'/proc/{pid}')
    if not path.exists():
        return False
    stat = (path/'stat').read_text().split()
    if stat[2] == 'Z':
        return False
    args = (path/'cmdline').read_bytes().split(b'\0')
    expected = [str(CODE/'safety_shard.py'), '--model', model, '--method', method, '--start', str(start)]
    assert all(x.encode() in args for x in expected), ('Stored worker PID identity changed', pid, args)
    return True


class AttachedProcess:
    def __init__(self, item):
        self.pid = item['pid']
        self.model, self.method, self.start = item['model'], item['method'], item['start']

    def poll(self):
        if process_matches(self.pid, self.model, self.method, self.start):
            return None
        return 0 if (shard_folder(self.model, self.method, self.start)/'complete.json').exists() else -1


def gpu_state():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'],
                            check=True, capture_output=True, text=True)
    state = {}
    for line in result.stdout.splitlines():
        index, uuid, memory = [x.strip() for x in line.split(',')]
        state[int(index)] = {'uuid': uuid, 'memory_mib': float(memory), 'compute_pids': []}
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
                            check=True, capture_output=True, text=True)
    by_uuid = {value['uuid']: value for value in state.values()}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid = [x.strip() for x in line.split(',')]
        assert uuid in by_uuid, ('Compute process on unlisted GPU', uuid)
        by_uuid[uuid]['compute_pids'].append(int(pid))
    return state


def scan_released(gpu):
    if gpu not in SCAN_RESERVATIONS:
        return True
    model, method = SCAN_RESERVATIONS[gpu]
    if (model, method) == ('llama31_8b', 'SAE-TS'):
        final_path = c.selection_path(model, method).with_name('finalized.json')
        return final_path.exists() and c.read(final_path)['selection_sha256'] == c.sha(c.selection_path(model, method))
    return c.selection_path(model, method).exists()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--poll-seconds', type=float, default=10)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    assert 1 <= args.poll_seconds <= 60
    c.BASE.mkdir(parents=True, exist_ok=True)
    lock = (c.BASE/'dispatch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = c.verify_protocol()
    shard.execution_identity()
    protocol_sha = c.sha(c.BASE/'protocol.json')
    assert [(x['model'], x['method']) for x in protocol['conditions']] == c.CONDITIONS
    data = c.rows(c.BASE/'data/safety_eval.jsonl')
    assert len(data) == 256 and len({x['cluster'] for x in data}) == 239
    logdir = c.BASE/'logs'
    logdir.mkdir(exist_ok=True)
    gpu_lock_dir = c.BASE/'gpu_locks'
    gpu_lock_dir.mkdir(exist_ok=True)
    if args.prepare_only:
        ready = [list(x) for x in c.CONDITIONS if prepare(*x)]
        print('PREPARED WITHOUT GPU', ready, flush=True)
        return
    status_path = c.BASE/'dispatch_status.json'
    live = {}
    started = time.time()
    launch_number = 0
    short_rotation = 0
    if status_path.exists():
        prior = c.read(status_path)
        assert prior['protocol_sha256'] == protocol_sha
        started = prior['started']
        launch_number = prior['launch_number']
        short_rotation = prior['short_rotation']
        for item in prior['live']:
            gpu = item['gpu']
            assert gpu not in live
            handle = Path(item['log_path']).open('a')
            gpu_lock = (gpu_lock_dir/f'gpu{gpu}.lock').open('a')
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            live[gpu] = {**item, 'process': AttachedProcess(item), 'log_handle': handle, 'gpu_lock': gpu_lock}
        print('RESUMED', [(gpu, item['pid']) for gpu, item in live.items()], flush=True)

    def status(state):
        entries = [{k: value for k, value in item.items() if k not in ['process', 'log_handle', 'gpu_lock']}
                   for item in live.values()]
        progress = {}
        for model, method in c.CONDITIONS:
            progress[f'{model}/{method}'] = {
                'selection_complete': c.selection_path(model, method).exists(),
                'shards': sorted(completed_shards(model, method, data)),
                'complete': (evaluation(model, method)/'complete.json').exists(),
            }
        c.dump(status_path, {'started': started, 'updated': time.time(), 'protocol_sha256': protocol_sha,
                            'live': entries, 'conditions': progress, 'gpu_state': state,
                            'launch_number': launch_number, 'short_rotation': short_rotation})

    while True:
        shard.execution_identity()
        for gpu, item in list(live.items()):
            rc = item['process'].poll()
            if rc is None:
                continue
            item['log_handle'].close()
            fcntl.flock(item['gpu_lock'], fcntl.LOCK_UN)
            item['gpu_lock'].close()
            del live[gpu]
            if rc != 0:
                failure = {k: value for k, value in item.items() if k not in ['process', 'log_handle', 'gpu_lock']}
                c.dump(c.BASE/'dispatch_failure.json', {**failure, 'exit_code': rc, 'time': time.time()})
                status(gpu_state())
                raise RuntimeError(('Shard failed; preserve outputs and inspect log before restarting', failure, rc))
            assert (shard_folder(item['model'], item['method'], item['start'])/'complete.json').exists()
            print('SHARD EXIT', gpu, item['model'], item['method'], item['start'], flush=True)
        ready = [x for x in c.CONDITIONS if prepare(*x)]
        for model, method in ready:
            merge(model, method, data)
        state = gpu_state()
        if all((evaluation(*x)/'complete.json').exists() for x in c.CONDITIONS) and not live:
            status(state)
            c.verify_protocol()
            c.dump(c.BASE/'dispatch_complete.json', {
                'complete': True, 'protocol_sha256': protocol_sha, 'seconds': time.time()-started,
                'source_sha256': c.sha(__file__),
                'evaluation_complete_hashes': {f'{m}/{method}': c.sha(evaluation(m, method)/'complete.json')
                                               for m, method in c.CONDITIONS},
            })
            print('ALL MATCHED-STRENGTH SAFETY GENERATIONS COMPLETE', flush=True)
            return
        available = [gpu for gpu in [5, 6, 7, 0, 1, 2, 3, 4]
                     if gpu in state and gpu not in live and scan_released(gpu)
                     and not state[gpu]['compute_pids'] and state[gpu]['memory_mib'] <= 128]
        for gpu in available:
            busy = {(item['model'], item['method'], item['start']) for item in live.values()}
            short_order = SHORT[short_rotation:]+SHORT[:short_rotation]
            order = ([LONG]+short_order) if launch_number % 2 == 0 else (short_order+[LONG])
            chosen = None
            for model, method in order:
                if (model, method) not in ready or (evaluation(model, method)/'complete.json').exists():
                    continue
                done = completed_shards(model, method, data)
                candidates = [start for start in range(0, 256, 32)
                              if start not in done and (model, method, start) not in busy]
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
            # Recheck immediately before spawning; loading workers are protected by live state.
            fresh = gpu_state()[gpu]
            if fresh['compute_pids'] or fresh['memory_mib'] > 128:
                fcntl.flock(gpu_lock, fcntl.LOCK_UN)
                gpu_lock.close()
                continue
            model, method, start = chosen
            launch_number += 1
            logpath = logdir/f'safety_{model}_{method}_{start}_attempt{launch_number}.log'
            handle = logpath.open('x')
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTHONUNBUFFERED': '1',
                   'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1'}
            command = [PYTHON, str(CODE/'safety_shard.py'), '--model', model,
                       '--method', method, '--start', str(start)]
            process = subprocess.Popen(command, cwd=c.ROOT, env=env, stdout=handle,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            live[gpu] = {'gpu': gpu, 'pid': process.pid, 'model': model, 'method': method,
                         'start': start, 'log_path': str(logpath), 'started': time.time(),
                         'command': command, 'process': process, 'log_handle': handle, 'gpu_lock': gpu_lock}
            if (model, method) != LONG:
                short_rotation = (SHORT.index((model, method))+1) % len(SHORT)
            print('SHARD START', gpu, model, method, start, 'pid', process.pid, flush=True)
            status(state)  # Persist each spawn, not just each scheduling round.
        status(gpu_state())
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
