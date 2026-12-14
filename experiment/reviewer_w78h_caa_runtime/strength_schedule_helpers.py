"""Reassign completed primary GPUs to the largest remaining safety workload."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
CODE = Path(__file__).resolve().parent
BASE = ROOT / 'experiment/outputs/reviewer_w78h_caa_strength_20261110'

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)

def live(pid):
    status = Path(f'/proc/{pid}/stat')
    return status.exists() and status.read_text().split()[2] != 'Z'

def main():
    primaries = read(BASE / 'safety_launch.json')['runs']
    entries = read(BASE / 'safety_runs.json')['entries']
    running = {}
    history = []
    started = time.time()
    while True:
        pending = [e for e in entries if not Path(e['complete_path']).exists()
                   and not Path(e['failure_path']).exists()]
        for gpu, item in list(running.items()):
            code = item['process'].poll()
            if code is not None:
                item['record'].update(exit_code=code, ended_unix=time.time())
                assert code == 0, item['record']
                del running[gpu]
        if not pending and not running:
            save(BASE / 'helpers/redistribution_complete.json',
                 dict(status='complete', history=history, seconds=time.time()-started))
            print('REDISTRIBUTION_COMPLETE', flush=True)
            return
        counts = {model: sum(e['model'] == model for e in pending)
                  for model in ('gemma3_4b', 'llama31_8b', 'gemma3_12b')}
        for primary in primaries:
            gpu = primary['gpu']
            if gpu in running or live(primary['pid']) or not pending:
                continue
            marker = BASE / 'workers' / primary['model'] / primary['task'] / 'safety-only/T_S42/complete.json'
            assert marker.exists(), f'Primary exited without completion: {primary}'
            # Account for already assigned helpers to avoid one-model pileups.
            weights = {'gemma3_4b': 1., 'llama31_8b': 1.3, 'gemma3_12b': 2.}
            scores = {m: n * weights[m] / (1 + sum(v['record']['model'] == m for v in running.values()))
                      for m, n in counts.items() if n}
            if not scores:
                continue
            model = max(scores, key=scores.get)
            argv = [sys.executable, str(CODE / 'strength_safety.py'), '--mode', 'queue',
                    '--model', model, '--chunk-configs', '6']
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4',
                       TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1')
            log = BASE / 'logs' / f'redistributed_gpu{gpu}_{len(history)}_{model}.log'
            with log.open('w') as stream:
                proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            record = dict(gpu=gpu, model=model, pid=proc.pid, argv=argv, log=str(log),
                          started_unix=time.time(), pending_at_launch=counts[model])
            history.append(record)
            running[gpu] = dict(process=proc, record=record)
            print('HELPER_LAUNCH', json.dumps(record), flush=True)
        save(BASE / 'helpers/redistribution_status.json',
             dict(pid=os.getpid(), pending=counts, history=history,
                  active_helper_gpus=list(running), updated_unix=time.time()))
        time.sleep(10)

if __name__ == '__main__':
    main()
