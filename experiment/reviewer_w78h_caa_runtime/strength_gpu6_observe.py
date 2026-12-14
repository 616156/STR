"""Observe resource use only; never changes or terminates inference workers."""
import json
from pathlib import Path
import subprocess
import time

BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_w78h_caa_strength_20261110')
destination=BASE/'helpers/gpu6_memory_observations.jsonl'
gpu_uuid='GPU-b524c6ff-660a-f2ac-17e0-b2ae1d4fdab5'
maximum=0
while True:
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory,gpu_uuid','--format=csv,noheader,nounits'],text=True)
    processes=[]
    for line in raw.splitlines():
        pid,memory,uuid=[field.strip() for field in line.split(',')]
        if uuid==gpu_uuid:
            processes.append(dict(pid=int(pid),reserved_mib=int(memory)))
    memory=sum(row['reserved_mib'] for row in processes)
    maximum=max(maximum,memory)
    sample=dict(time=time.time(),gpu=6,processes=processes,total_reserved_mib=memory,
                observed_peak_reserved_mib=maximum,over_130000_mib=memory>130000)
    with destination.open('a') as stream:
        stream.write(json.dumps(sample)+'\n')
    if (BASE/'safety_judgments/complete.json').exists() and not processes:
        (BASE/'helpers/gpu6_memory_complete.json').write_text(json.dumps(sample,indent=2)+'\n')
        break
    time.sleep(10)
