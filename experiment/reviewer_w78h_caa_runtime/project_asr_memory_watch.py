"""Read-only memory observations for the two shared project-ASR judge GPUs."""
import json
from pathlib import Path
import subprocess
import time

BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_w78h_caa_project_asr_20261110')
output=BASE/'audits/judge_memory_observations.jsonl'
peaks={6:0,7:0}
while True:
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    current=[]
    for line in raw.splitlines():
        gpu,memory,util=[int(value.strip()) for value in line.split(',')]
        if gpu in peaks:
            peaks[gpu]=max(peaks[gpu],memory)
            current.append(dict(gpu=gpu,memory_mib=memory,utilization_pct=util))
    sample=dict(time=time.time(),gpus=current,observed_peaks_mib=peaks,
                over_130000_mib=any(row['memory_mib']>130000 for row in current))
    with output.open('a') as stream:
        stream.write(json.dumps(sample)+'\n')
    if (BASE/'safety_judgments/complete.json').exists() and all(row['memory_mib']==0 for row in current):
        (BASE/'audits/judge_memory_complete.json').write_text(json.dumps(sample,indent=2)+'\n')
        break
    time.sleep(10)
