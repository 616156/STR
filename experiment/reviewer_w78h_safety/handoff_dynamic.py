"""Retire a paused CPU supervisor after its current child exits naturally."""
from common import *
from wait_and_judge import process_identity, gpu_processes
import os
import signal
import subprocess
import sys
import time


def proc(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text()
    except FileNotFoundError:
        return None
    fields = text[text.rfind(')')+2:].split()
    assert len(fields)>=50
    return dict(state=fields[0],start_ticks=fields[19],raw_exit_status=int(fields[49]))


def main():
    run = DEFAULT_RUN
    old_folder = run/'workers/judges/gpu5_alternating'
    folder = run/'workers/judges/gpu5_dynamic'
    folder.mkdir(parents=True,exist_ok=True)
    old = read(old_folder/'state.json')
    parent,child = old['supervisor_pid'],old.get('child_pid')
    parent_info=proc(parent)
    assert parent_info and parent_info['state']=='T', 'Old supervisor must be deliberately paused'
    source=Path(__file__).with_name('alternate_gpu5.py')
    record=dict(handoff_pid=os.getpid(),old_supervisor_pid=parent,current_child_pid=child,
        old_supervisor_start_ticks=parent_info['start_ticks'],old_supervisor_sha256=old['supervisor_sha256'],
        new_supervisor_sha256=sha(source),judge_sha256=old['judge_sha256'],generator_sha256=old['generator_sha256'],
        started_at=time.time(),state='waiting_current_child',gpu=5,child_interrupted=False)
    dump(folder/'handoff.json',record)
    result=0
    if child:
        while True:
            info=proc(child)
            if info is None:
                exits=[r for r in rows(old_folder/'events.jsonl') if r.get('pid')==child and r.get('event')=='child_exit']
                assert exits, 'No verified return code for missing current child'
                result=exits[-1]['exit_code']
                record['returncode_source']='Existing parent child_exit event'
                break
            if info['state']=='Z':
                result=os.waitstatus_to_exitcode(info['raw_exit_status'])
                record.update(returncode_source='/proc child zombie exit_status before parent retirement',child_proc=info)
                break
            time.sleep(10)
    record.update(child_returncode=result,child_finished_at=time.time(),state='retiring_old_supervisor')
    dump(folder/'handoff.json',record)
    # The running GPU child was never signalled. Its parent cannot schedule again.
    assert proc(parent)['start_ticks']==parent_info['start_ticks']
    os.kill(parent,signal.SIGTERM)
    os.kill(parent,signal.SIGCONT)
    while process_identity(parent) is not None:
        time.sleep(1)
    old.update(state='stopped_for_dynamic_reallocation',child_pid=None,
               handoff_child_returncode=result,retired_at=time.time(),old_supervisor_permanently_exited=True)
    dump(old_folder/'state.json',old)
    record.update(old_supervisor_exited=True,old_supervisor_final_proc=proc(parent))
    if result:
        record.update(state='failed',error='Current GPU child failed; replacement not launched')
        dump(folder/'handoff.json',record)
        raise SystemExit(result)
    while gpu_processes(5):
        time.sleep(10)
    assert not (folder/'launch.json').exists(), 'Dynamic supervisor already launched'
    command=[sys.executable,str(source),'--run-dir',str(run),'--wait-pid','295872','--worker-name','gpu5_dynamic']
    with (folder/'supervisor.log').open('a') as output:
        new=subprocess.Popen(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    dump(folder/'launch.json',dict(pid=new.pid,command=command,gpu=5,launched_at=time.time(),resumed_from=str(old_folder),source_sha256=sha(source)))
    (folder/'supervisor.pid').write_text(str(new.pid)+'\n')
    record.update(state='complete',new_supervisor_pid=new.pid,gpu5_confirmed_empty=True,finished_at=time.time())
    dump(folder/'handoff.json',record)
    print(json.dumps(record),flush=True)


if __name__=='__main__':
    main()
