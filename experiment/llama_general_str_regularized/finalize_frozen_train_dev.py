"""CPU-only completion watcher; audit before the one final statistical analysis."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/home/hnyu/NeuroSep')
CODE=Path(__file__).resolve().parent
BASE=ROOT/'experiment/outputs/llama_general_str_regularized_20261109/frozen_train_dev_diagnostic'

def write(path,value):
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    with (BASE/'finalize.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(BASE/'finalize_launch.json',dict(pid=os.getpid(),started_unix=time.time(),cpu_only=True))
        while not (BASE/'complete.json').exists():time.sleep(20)
        records=[]
        for name in ['audit_frozen_train_dev.py','analyze_frozen_train_dev.py']:
            started=time.time()
            process=subprocess.run([sys.executable,str(CODE/name)],cwd=ROOT,check=True)
            records.append(dict(script=str(CODE/name),returncode=process.returncode,seconds=time.time()-started))
        write(BASE/'delivery_complete.json',dict(records=records,completed_unix=time.time(),cpu_only=True))
        print('DIAGNOSTIC_AUDIT_AND_ANALYSIS_COMPLETE',flush=True)

if __name__=='__main__':main()
