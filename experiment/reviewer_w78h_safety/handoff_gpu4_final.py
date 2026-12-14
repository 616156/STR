"""Move the final judge to a reserved free GPU without interrupting generation."""
from common import *
from handoff_dynamic import proc
from wait_and_judge import process_identity, gpu_processes
import os
import signal
import subprocess
import sys
import time


def main():
    run = DEFAULT_RUN
    old_folder = run / 'workers/judges/gpu5_dynamic'
    folder = run / 'workers/judges/gpu4_final'
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / 'launch.json').exists(), 'Already launched'
    old = read(old_folder / 'state.json')
    parent = old['supervisor_pid']
    assert old['state'] == 'generating', old['state']
    parent_before = proc(parent)
    assert parent_before and parent_before['state'] != 'Z'
    assert b'alternate_gpu5.py' in Path(f'/proc/{parent}/cmdline').read_bytes()
    assert proc(378277)['state'] == 'T', 'Root pool must remain paused'
    assert not gpu_processes(4), 'GPU4 must be free and reserved'
    judge_source = Path(__file__).with_name('judge.py')
    assert sha(judge_source) == old['judge_sha256']
    assert sha(run / 'safety_protocol.json') == old['protocol_sha256']
    # Pause only the CPU dispatcher; its existing GPU generation child continues.
    os.kill(parent, signal.SIGSTOP)
    while proc(parent)['state'] != 'T':
        time.sleep(.05)
    old = read(old_folder / 'state.json')
    assert old['state'] == 'generating', 'State changed before pause; inspect manually'
    child = old['child_pid']
    child_before = proc(child)
    record = dict(state='judging', handoff_pid=os.getpid(), gpu=4,
        old_supervisor_pid=parent, old_supervisor_proc=parent_before,
        old_supervisor_sha256=old['supervisor_sha256'], current_generation_pid=child,
        generation_child_initial_proc=child_before, generation_child_interrupted=False,
        judge_sha256=sha(judge_source), protocol_sha256=sha(run/'safety_protocol.json'),
        handoff_sha256=sha(__file__), started_at=time.time())
    dump(folder/'handoff.json', record)
    command = [sys.executable, str(judge_source), '--run-dir', str(run),
               '--shard', '0', '--shards', '1', '--watch']
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '4'
    with (folder/'judge.log').open('a') as output:
        judge = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True)
    record.update(judge_pid=judge.pid, judge_command=command)
    dump(folder/'launch.json', dict(pid=judge.pid, gpu=4, command=command,
                                  source_sha256=sha(judge_source), launched_at=time.time()))
    (folder/'judge.pid').write_text(str(judge.pid)+'\n')
    dump(folder/'state.json', record)
    retired = False
    while True:
        if not retired:
            child_info = proc(child)
            result = None
            if child_info is None:
                exits = [r for r in rows(old_folder/'events.jsonl')
                         if r.get('pid') == child and r.get('event') == 'child_exit']
                assert exits, 'No verified generation return code'
                result = exits[-1]['exit_code']
                record['returncode_source'] = 'Parent child_exit event'
            elif child_info['state'] == 'Z':
                result = os.waitstatus_to_exitcode(child_info['raw_exit_status'])
                record.update(returncode_source='/proc zombie exit_status',
                              generation_child_final_proc=child_info)
            if result is not None:
                record.update(generation_child_returncode=result, generation_finished_at=time.time())
                assert proc(parent)['start_ticks'] == parent_before['start_ticks']
                os.kill(parent, signal.SIGTERM)
                os.kill(parent, signal.SIGCONT)
                while process_identity(parent) is not None:
                    time.sleep(.5)
                retired = True
                old.update(state='stopped_for_gpu4_final_handoff', child_pid=None,
                    handoff_child_returncode=result, retired_at=time.time(),
                    old_supervisor_permanently_exited=True)
                dump(old_folder/'state.json', old)
                record.update(old_supervisor_permanently_exited=True, gpu5_processes=gpu_processes(5))
                dump(folder/'handoff.json', record)
                if result != 0:
                    judge.terminate()
                    judge.wait()
                    record.update(state='failed', error='Generation child failed', judge_exit_code=judge.returncode)
                    dump(folder/'state.json', record)
                    raise SystemExit(result)
        code = judge.poll()
        if code is not None:
            record.update(judge_exit_code=code, judge_finished_at=time.time())
            if code != 0:
                record.update(state='failed', error='GPU4 judge failed')
                dump(folder/'state.json', record)
                raise SystemExit(code)
            if retired:
                break
        record['updated_at'] = time.time()
        dump(folder/'state.json', record)
        time.sleep(10)
    complete = len(list((run/'safety_judgments').glob('*/official.complete.json')))
    assert complete == 108, complete
    while gpu_processes(4):
        time.sleep(2)
    record.update(state='complete', completed_configs=complete, gpu4_confirmed_empty=True,
                  finished_at=time.time())
    dump(folder/'state.json', record)
    dump(folder/'handoff.json', record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
