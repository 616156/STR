"""Continue paired engineering verification after CPU-only parser repair."""
from prepare import *
import subprocess,os,time
E=BASE/'recovery/judge_oom_20261109';PY='/home/hnyu/miniconda3/bin/python';PAIR=[0,2]
assert read(E/'baseline_probe_exit.json')['returncode']==0
b=read(E/'baseline_ordinary64.json');source=BASE/b['model']/'evaluations'/b['split']/b['control_id']/'safety.jsonl';assert sha(source)==b['source_sha256']
s=read(BASE/'queue_status.json');owned={g for r in s['active'].values() for g in r.get('gpus',[r['gpu']])};assert not set(PAIR).intersection(owned)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True);used={x.split(',')[0].strip() for x in apps.split('\n') if x.strip()}
state=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True);info={int(p[0]):p for l in state.split('\n') if l.strip() and (p:=[x.strip() for x in l.split(',')])};assert all(info[g][1] not in used and int(info[g][2])<1024 for g in PAIR)
argv=[PY,str(CODE/'score_two_gpu.py'),'--entry','judge_pair_probe.py','--model','gemma3_4b','--mode','pair'];env={**os.environ,'CUDA_VISIBLE_DEVICES':'0,2','OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','PYTORCH_ALLOC_CONF':'expandable_segments:True'}
with (E/'pair_probe.log').open('a') as f:rc=subprocess.run(argv,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
dump(E/'pair_probe_exit.json',dict(time=time.time(),returncode=rc,argv=argv,visible='0,2',prior_cpu_error=str(E/'pair_probe_argument_error')))
assert rc==0 and read(E/'pair_probe_pass.json')['passed']
dump(E/'pair_probe_watch_complete.json',dict(time=time.time(),passed=True,baseline_reused=True,parser_error_archived=True));print('PAIR BRIDGE COMPLETE',flush=True)
