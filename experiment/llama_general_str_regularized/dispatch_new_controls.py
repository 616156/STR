"""Launch parent-authorized controller fitting only after per-seed CPU audit."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
CODE = ROOT / 'experiment/llama_general_str_regularized'
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
OUT = BASE / 'models/llama31_8b'
GPUS = {42: 0, 43: 4, 44: 5}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def main():
    jobs, finished = {}, set()
    policy = dict(pid=os.getpid(), seed_gpu=GPUS, launch_after='TC complete and independent per-seed final CPU audit PASS',
                  controller_script=str(CODE / 'finish_control_bundle.py'), no_test_access=True)
    dump(BASE / 'new_control_dispatch.json', policy)
    while len(finished) < 3:
        for seed, gpu in GPUS.items():
            destination = BASE / 'control_bundles' / f'new_STR_seed{seed}'
            if seed in finished:
                continue
            if seed in jobs:
                process, stream = jobs[seed]
                code = process.poll()
                if code is None:
                    continue
                stream.close()
                assert code == 0, f'Control bundle seed {seed} failed with exit {code}; inspect log; do not bypass CAA parity'
                assert (destination / 'complete.json').exists()
                finished.add(seed)
                print(json.dumps(dict(seed=seed, status='complete', gpu=gpu)), flush=True)
                continue
            if (destination / 'complete.json').exists():
                finished.add(seed)
                continue
            if not (OUT / 'tc' / str(seed) / 'complete.json').exists():
                continue
            audit_log = BASE / 'logs' / f'training_final_audit_seed{seed}.log'
            with audit_log.open('w') as stream:
                subprocess.run([sys.executable, str(CODE / 'audit_training.py'), '--seed', str(seed), '--require-complete'],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdout=stream, stderr=subprocess.STDOUT, check=True)
            audit_path = BASE / 'audits' / f'training_final_seed{seed}.json'
            audit = json.loads(audit_path.read_text())
            assert audit['all_complete'] and audit['passed_available_checks']
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4',
                               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
            command = [sys.executable, str(CODE / 'finish_control_bundle.py'), '--variant', 'new_STR', '--seed', str(seed)]
            log_path = BASE / 'logs' / f'control_bundle_new_STR_seed{seed}.log'
            stream = log_path.open('w')
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            launch = dict(seed=seed, variant='new_STR', gpu=gpu, pid=process.pid, command=command,
                          environment={k: environment[k] for k in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'TOKENIZERS_PARALLELISM', 'PYTHONUNBUFFERED')},
                          log_path=str(log_path), independent_audit_path=str(audit_path),
                          independent_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                          launch_unix=time.time(), controller_script_sha256=hashlib.sha256((CODE / 'finish_control_bundle.py').read_bytes()).hexdigest())
            dump(destination / 'launch.json', launch)
            jobs[seed] = process, stream
            print(json.dumps(dict(seed=seed, status='launched', gpu=gpu, pid=process.pid, log=str(log_path))), flush=True)
        time.sleep(20)
    dump(BASE / 'new_control_dispatch_complete.json', dict(policy=policy, completed_seeds=sorted(finished), finished_unix=time.time()))


if __name__ == '__main__':
    main()
