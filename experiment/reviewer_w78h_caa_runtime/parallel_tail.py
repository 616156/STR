"""Checkpoint-boundary scheduling of this pilot's own jobs; no data choices."""
import os,sys,time,json,signal,subprocess
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep')
B=ROOT/'experiment/outputs/reviewer_w78h_caa_pilot_20261110'
C=Path(__file__).resolve().parent
PY=sys.executable
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def worker_done(m,t):return (B/'workers'/m/t/'fit-target/T_S42/complete.json').exists()
def t_done(t):return (B/'safety_generations/gemma3_12b'/t/'T_OPIUM_seed42/complete.json').exists()
def fit_cmd(t):return [PY,str(C/'prefit_method.py'),'--model','gemma3_12b','--task',t,'--method','OPIUM']
def safety_cmd(t,methods):return [PY,str(C/'safety_helper.py'),'--model','gemma3_12b','--task',t,'--methods',methods]
def terminated(pid):
 p=Path('/proc')/str(pid)/'stat'
 return not p.exists() or p.read_text().split()[2]=='Z'
def stop_original(pid):
 if terminated(pid):return
 cmd=(Path('/proc')/str(pid)/'cmdline').read_bytes().replace(b'\0',b' ').decode()
 assert 'reviewer_w78h_caa_runtime/target_worker.py' in cmd and 'gemma3_12b' in cmd,cmd
 os.kill(pid,signal.SIGTERM)
 deadline=time.time()+30
 while not terminated(pid) and time.time()<deadline:time.sleep(.5)
 assert terminated(pid),'Original worker did not terminate'
 return cmd
plans=[
 dict(name='prefit_syc_opium',gpu=7,ready=lambda:'PREFIT_COMPLETE' in (B/'logs/prefit_gemma3_12b_truthfulness_SSV.log').read_text(),cmd=fit_cmd('sycophancy')),
 dict(name='prefit_truth_opium',gpu=3,ready=lambda:worker_done('llama31_8b','sycophancy'),cmd=fit_cmd('truthfulness')),
 dict(name='safety_truth_off_caa',gpu=0,ready=lambda:worker_done('gemma3_4b','truthfulness'),cmd=safety_cmd('truthfulness','off,CAA')),
 dict(name='safety_syc_off_caa',gpu=1,ready=lambda:worker_done('gemma3_4b','sycophancy'),cmd=safety_cmd('sycophancy','off,CAA')),
 dict(name='safety_truth_ssv_opium',gpu=4,ready=lambda:t_done('truthfulness'),cmd=safety_cmd('truthfulness','SSV,OPIUM'),stop=1141693),
 dict(name='safety_syc_ssv_opium',gpu=5,ready=lambda:t_done('sycophancy'),cmd=safety_cmd('sycophancy','SSV,OPIUM'),stop=1141694),
]
runs={};start=time.time()
while len(runs)<len(plans) or any(x['process'].poll() is None for x in runs.values()):
 for item in plans:
  if item['name'] in runs or not item['ready']():continue
  previous=stop_original(item['stop']) if item.get('stop') else None
  time.sleep(3)
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(item['gpu']),PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false')
  log=B/'logs'/('tail_'+item['name']+'.log')
  with log.open('w') as f:pr=subprocess.Popen(item['cmd'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  runs[item['name']]=dict(process=pr,pid=pr.pid,gpu=item['gpu'],cmd=item['cmd'],log=str(log),started_unix=time.time(),stopped_pid=item.get('stop'),stopped_argv=previous)
  print('TAIL_LAUNCHED',item['name'],item['gpu'],pr.pid,flush=True)
 status={n:{**{k:v for k,v in x.items() if k!='process'},'exit_code':x['process'].poll()} for n,x in runs.items()}
 dump(B/'parallel_tail_status.json',dict(runs=status,pending=[p['name'] for p in plans if p['name'] not in runs],seconds=time.time()-start))
 assert all(x['process'].poll() in (None,0) for x in runs.values()),'Tail worker failed; inspect logs'
 assert time.time()-start<7200,'Tail scheduler timeout'
 time.sleep(5)
print('PARALLEL_TAIL_COMPLETE',flush=True)
