"""Deferred engineering probe uses drained physical6,7 only; never interrupts workers."""
from prepare import *
import subprocess,time,os,argparse
p=argparse.ArgumentParser();p.add_argument('--gpus',default='6,7');a=p.parse_args();PAIR=[int(x) for x in a.gpus.split(',')];assert len(PAIR)==len(set(PAIR))==2
PY='/home/hnyu/miniconda3/bin/python';E=BASE/'recovery/judge_oom_20261109'
while True:
 state=read(BASE/'queue_status.json');owned={int(g) for r in state.get('active',{}).values() for g in r.get('gpus',[r['gpu']])}
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 used={line.split(',')[0].strip() for line in apps.split('\n') if line.strip()}
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
 details={int(p[0]):dict(uuid=p[1],used=int(p[2])) for line in gpu.split('\n') if line.strip() and (p:=[s.strip() for s in line.split(',')])}
 free=not owned.intersection(set(PAIR)) and all(details[i]['uuid'] not in used and details[i]['used']<1024 for i in PAIR)
 dump(E/'pair_probe_watch.json',dict(time=time.time(),pid=os.getpid(),free=free,queue_owned=list(owned),gpus={str(i):details[i] for i in PAIR}))
 if free:break
 time.sleep(15)
assert not set(read(BASE/'gpu_pool.json')['gpus']).intersection(set(PAIR))
dump(E/'pair_probe_start_checks.json',dict(time=time.time(),queue=state,physical=details,all_free=True,authorization='root Nov9 permit automatic probe after reserved pair drains; preserve root single-GPU pool',reserved_pair=PAIR))
for name,visible,argv in [('baseline',str(PAIR[0]),[PY,str(CODE/'judge_pair_baseline.py'),'--model','gemma3_4b','--mode','baseline']),('pair',','.join(map(str,PAIR)),[PY,str(CODE/'score_two_gpu.py'),'--entry','judge_pair_probe.py','--model','gemma3_4b','--mode','pair'])]:
 log=E/(name+'_probe.log');env={**os.environ,'CUDA_VISIBLE_DEVICES':visible,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','PYTORCH_ALLOC_CONF':'expandable_segments:True'}
 with log.open('a') as f:r=subprocess.run(argv,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
 dump(E/(name+'_probe_exit.json'),dict(time=time.time(),returncode=r.returncode,argv=argv,visible=visible))
 if r.returncode:raise RuntimeError(name+' probe failed; retained for inspection; no batch fallback')
assert read(E/'pair_probe_pass.json')['passed']
dump(E/'pair_probe_watch_complete.json',dict(time=time.time(),passed=True));print('PAIR BRIDGE COMPLETE',flush=True)
