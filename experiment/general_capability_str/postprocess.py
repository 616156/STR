"""Finish the frozen experiment automatically once all GPU workers exit."""
from pathlib import Path
import fcntl
import json
import subprocess
import time

ROOT = Path('/home/hnyu/NeuroSep')
CODE = ROOT / 'experiment/general_capability_str'
BASE = ROOT / 'experiment/outputs/general_capability_str_20261109'
PY = '/home/hnyu/miniconda3/bin/python'


def save(value):
    p = BASE / 'postprocess_state.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(p)


def main():
    with (BASE / 'postprocess.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(status='waiting_for_evaluation', started=time.time(), steps=[])
        save(status)
        while True:
            queue = json.loads((BASE / 'scheduler_state.json').read_text())
            failed = [r['name'] for r in queue['tasks'] if r['status'] == 'failed']
            if failed:
                status.update(status='blocked_by_failed_evaluation', failed=failed)
                save(status)
                raise RuntimeError(f'Failed GPU tasks: {failed}')
            if all(r['status'] == 'complete' for r in queue['tasks']):
                break
            time.sleep(20)
        commands = [
            [PY, str(CODE / 'analyze_results.py')],
            [PY, str(CODE / 'plot_results.py')],
            [PY, str(CODE / 'audit_evaluation_outputs.py'), '--rescore', '--hash-assets'],
        ]
        for cmd in commands:
            step = dict(command=cmd, started=time.time(), status='running')
            status['steps'].append(step)
            status['status'] = 'processing'
            save(status)
            result = subprocess.run(cmd, cwd=ROOT)
            step.update(returncode=result.returncode, finished=time.time(),
                        status='complete' if result.returncode == 0 else 'failed')
            save(status)
            if result.returncode:
                status['status'] = 'failed'
                save(status)
                raise RuntimeError(f'Postprocessing failed: {cmd}')
        summary = json.loads((BASE / 'results/quick/summary.json').read_text())
        audit = json.loads((BASE / 'audits/evaluation_outputs.json').read_text())
        assert summary['complete'] and audit['all_complete']
        status.update(status='complete', finished=time.time())
        save(status)
        print('FINAL RESULTS, FIGURES AND EVALUATION AUDIT COMPLETE', flush=True)


if __name__ == '__main__':
    main()
