"""Operational tail balancing, leaving frozen training/evaluation code untouched.
Temporarily pause only our queue parent; its 12 evaluation children keep running.
Complete last four configurations on distinct GPUs, then resume the original queue.
"""
import concurrent.futures,os,psutil,signal,subprocess,sys,threading,time
from experiment.src.v8_common import *
PID=2452125
FIRST=['B0']+[f'{m}_{s}' for s in [42,43] for m in 'ABCDE']+['A_44']
LAST=['B_44','C_44','D_44','E_44']
lock=threading.Lock()
def run(label,gpu,tag):
 root=OUT/f'test/{label}'
 if (root/'complete.json').exists():return
 cmd=[sys.executable,'-m','experiment.src.v8_experiment','evaluate','--label',label]
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
 def record(event,**more):
  with lock:
   with (OUT/'execution_ledger.jsonl').open('a') as f:f.write(json.dumps(dict(event=event,tag=tag,gpu=gpu,time=time.time(),command=cmd,source='tail_balance',**more))+'\n')
 start=time.time();record('start');log(f'BALANCED START {tag} GPU{gpu}')
 with (OUT/f'logs/{tag}.log').open('a') as f:z=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
 record('end',exit_code=z.returncode,seconds=time.time()-start)
 assert z.returncode==0 and (root/'complete.json').exists(),f'{tag} failed'
 log(f'BALANCED DONE {tag}')
def main():
 proc=psutil.Process(PID);assert proc.cmdline()[1:3]==['-m','experiment.scripts.run_v8_progressive'];assert read(OUT/'execution_status.json')['status']=='TEST'
 assert all((OUT/f'test/{l}/generations.metadata.json').exists() for l in FIRST)
 assert all(not (OUT/f'test/{l}').exists() for l in LAST),'Tail already dispatched; do not interfere'
 children={}
 for child in proc.children():
  cmd=child.cmdline()
  if '--label' in cmd:children[cmd[cmd.index('--label')+1]]=child.pid
 assert set(FIRST)==set(children)
 audit=dict(status='WAITING_FOR_FIRST_WAVE',timestamp=time.time(),parent_pid=PID,children=children,last_gpu_assignment=dict(zip(LAST,[2,3,4,5])),ppl_gpus=[6,7],frozen_code_unchanged=True,note='Parent wall-clock end records include the operational pause; not exclusive GPU execution time.')
 os.kill(PID,signal.SIGSTOP)
 try:
  dump(OUT/'tail_balance.json',audit);log('Paused queue parent only; first-wave evaluations continue')
  while not all((OUT/f'test/{l}/scoring_complete.json').exists() for l in FIRST):
   for l,pid in children.items():
    if (OUT/f'test/{l}/scoring_complete.json').exists():continue
    assert psutil.pid_exists(pid) and psutil.Process(pid).status()!=psutil.STATUS_ZOMBIE,f'First-wave child failed: {l}'
   time.sleep(3)
  audit.update(status='BALANCED_TAIL',first_wave_scored_time=time.time());dump(OUT/'tail_balance.json',audit)
  missing=[l for l in FIRST if not (OUT/f'test/{l}/complete.json').exists()]
  def finish_ppl(labels,gpu):
   for label in labels:run(label,gpu,'tail_ppl_'+label)
  with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
   jobs=[pool.submit(run,label,gpu,'test_'+label) for label,gpu in zip(LAST,[2,3,4,5])]
   jobs += [pool.submit(finish_ppl,missing[0::2],6),pool.submit(finish_ppl,missing[1::2],7)]
   for job in jobs:job.result()
  audit.update(status='COMPLETE',completed_time=time.time());dump(OUT/'tail_balance.json',audit)
 except Exception as e:
  audit.update(status='FAILED',error=str(e),time=time.time());dump(OUT/'tail_balance.json',audit);raise
 finally:
  if psutil.pid_exists(PID):os.kill(PID,signal.SIGCONT)
  log('Resumed original queue parent')
if __name__=='__main__':main()
