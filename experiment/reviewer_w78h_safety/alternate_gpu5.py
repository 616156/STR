"""Serial GPU5 judge/all-model one-config generation supervisor; numerical code unchanged."""
from common import *
from wait_and_judge import process_identity, gpu_processes
import argparse
import fcntl
import os
import subprocess
import sys
import time
import statistics

EXPECTED_GENERATOR = 'e663931b971ccb36de723daedbe9acc40f85938c8c0b2d509ae49ade0174bf3b'


def generation_available(entries):
    """Advisory CPU lock probe; generator still owns the definitive atomic claim."""
    available = []
    for entry in entries:
        if entry['task'] == 'shared':
            continue
        complete = Path(entry['complete_path'])
        if complete.exists():
            continue
        vector = Path(entry['vector_path'])
        marker = vector.with_suffix('.complete.json') if entry['method'] == 'CAA' else vector.parent / 'complete.json'
        if not vector.exists() or not marker.exists():
            continue
        lock = complete.parent / '.generation.lock'
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open('a') as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                if not complete.exists():
                    available.append(entry['run_id'])
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    return available


def select_model(entries, available):
    defaults = {'gemma3_12b':450., 'gemma3_4b':410., 'llama31_8b':273.}
    eligible = {e['model'] for e in entries if e['run_id'] in available}
    estimates = {}
    for model, default in defaults.items():
        chosen = [e for e in entries if e['model']==model and e['task']!='shared']
        pending = [e for e in chosen if not Path(e['complete_path']).exists()]
        durations = [read(e['complete_path']).get('seconds') for e in chosen if Path(e['complete_path']).exists()]
        durations = [float(x) for x in durations if isinstance(x,(float,int)) and x>0]
        median = statistics.median(durations) if durations else default
        estimates[model] = dict(pending_configs=len(pending), median_seconds=median,
                               estimated_remaining_seconds=len(pending)*median, eligible=model in eligible)
    if not eligible:
        return None, estimates
    model = max(sorted(eligible), key=lambda key: estimates[key]['estimated_remaining_seconds'])
    return model, estimates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--wait-pid', type=int, default=295872)
    parser.add_argument('--worker-name', default='gpu5_dynamic')
    args = parser.parse_args()
    run = args.run_dir
    assert '/' not in args.worker_name and args.worker_name not in ['', '.', '..']
    folder = run / 'workers/judges' / args.worker_name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'supervisor.lock').open('x') as stream:
        stream.write(str(os.getpid()) + '\n')
    entries = entries_from_manifest(run / 'safety_runs.json')
    assert len(entries) == 108
    judge = Path(__file__).with_name('judge.py')
    generator = ROOT / 'experiment/reviewer_w78h_orchestrate/generate_safety.py'
    assert sha(generator) == EXPECTED_GENERATOR
    state = dict(supervisor_pid=os.getpid(), gpu=5, state='waiting_baseline', wait_pid=args.wait_pid,
                 baseline_start_ticks=process_identity(args.wait_pid), started_at=time.time(),
                 supervisor_sha256=sha(__file__), judge_sha256=sha(judge),
                 generator_sha256=sha(generator), protocol_sha256=sha(run/'safety_protocol.json'),
                 policy='Serial full-ready nonwatch judge, then at most one all-model config. Choose largest remaining count times observed steered median runtime among ready/unlocked models; CPU metadata only, no score-based selection.',
                 baseline_terminated=False, cycles=0)
    dump(folder/'state.json', state)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='5', OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')

    def update(**values):
        state.update(values, updated_at=time.time())
        dump(folder/'state.json', state)

    def wait_empty():
        while True:
            active = gpu_processes(5)
            if not active:
                return
            update(state='waiting_gpu_empty', active_gpu_processes=active)
            time.sleep(10)

    def run_child(kind, command):
        assert sha(judge) == state['judge_sha256'], 'Judge code changed'
        assert sha(generator) == state['generator_sha256'], 'Generator code changed'
        assert sha(run/'safety_protocol.json') == state['protocol_sha256'], 'Frozen protocol changed'
        wait_empty()
        sequence = state['cycles'] + 1
        log = folder / f'{sequence:04d}_{kind}.log'
        with log.open('a') as output:
            child = subprocess.Popen(command, env=env, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
            update(state=kind, cycles=sequence, child_pid=child.pid, child_command=command, child_log=str(log))
            append(folder/'events.jsonl', dict(event='child_start', kind=kind, pid=child.pid, command=command,
                                             source_sha256=sha(judge if kind=='judging' else generator), time=time.time()))
            print('START', kind, child.pid, str(log), flush=True)
            result = child.wait()
        append(folder/'events.jsonl', dict(event='child_exit', kind=kind, pid=child.pid, exit_code=result, time=time.time()))
        update(child_exit_code=result, child_finished_at=time.time())
        if result:
            raise RuntimeError(f'{kind} process {child.pid} failed with exit code {result}; see {log}')
        # Do not allow either model to overlap the next subprocess, even briefly.
        wait_empty()
        update(child_pid=None)
        return log

    try:
        identity = state['baseline_start_ticks']
        while identity is not None and process_identity(args.wait_pid) == identity:
            time.sleep(10)
        baseline = [e for e in entries if e['model']=='gemma3_12b' and e['task']=='shared']
        assert len(baseline)==4 and all(Path(e['complete_path']).exists() for e in baseline), 'Baseline exited before all four G12 off configurations completed'
        update(baseline_finished_at=time.time())
        wait_empty()
        generation_cooldown_until = 0.
        while True:
            judged = [e for e in entries if (run/'safety_judgments'/e['run_id']/'official.complete.json').exists()]
            if len(judged)==108:
                update(state='completed', child_pid=None, finished_at=time.time(), safety_judged=108)
                print('ALL108_JUDGED', flush=True)
                return
            ready_judges = [e for e in entries if Path(e['complete_path']).exists()
                            and not (run/'safety_judgments'/e['run_id']/'official.complete.json').exists()]
            if ready_judges:
                update(ready_judges=len(ready_judges), safety_judged=len(judged))
                run_child('judging', [sys.executable,str(judge),'--run-dir',str(run),
                    '--manifest',str(run/'safety_runs.json'),'--shard','0','--shards','1'])
            available = generation_available(entries) if time.time() >= generation_cooldown_until else []
            if available:
                selected_model, estimates = select_model(entries, available)
                update(available_generation_configs=available, selected_generation_model=selected_model, model_load_estimates=estimates)
                log = run_child('generating', [sys.executable,str(generator),'--base',str(run),
                    '--model',selected_model,'--task','all','--batch','64','--max-configs','1','--no-wait'])
                own_completions = [line for line in log.read_text().splitlines() if line.startswith('COMPLETE ')]
                assert len(own_completions)<=1, 'Bounded generator completed more than one configuration'
                if not own_completions:
                    generation_cooldown_until = time.time()+60
            else:
                update(state='waiting_ready', child_pid=None, safety_judged=len(judged), available_generation_configs=[])
                time.sleep(10)
    except Exception as exc:
        update(state='failed', error=type(exc).__name__+': '+str(exc), failed_at=time.time())
        print('SUPERVISOR_FAILED', repr(exc), flush=True)
        raise


if __name__=='__main__':
    main()
