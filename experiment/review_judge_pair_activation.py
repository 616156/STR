"""Root-owned one-shot GPU handoff, after exact bridge, exited probes and physical idle."""
from pathlib import Path
import os,json,time,hashlib,subprocess,fcntl,sys
ROOT=Path('/home/hnyu/NeuroSep');B=ROOT/'experiment/outputs/review_20261106/strength_sweep';E=B/'recovery/judge_oom_20261109';PAIR=[0,2]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,r):
 q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');os.replace(q,p)
def guards(pool,queue,bridge,watch,base_exit,pair_exit):
 assert not set(PAIR).intersection(pool['gpus'])
 assert pool['reserved_for_judge_pair']==PAIR
 assert bridge['passed'] and bridge['ordinary_token_exact'] and bridge['ordinary_scores_exact'] and watch['passed']
 assert base_exit['returncode']==pair_exit['returncode']==0
 assert base_exit['visible']=='0' and pair_exit['visible']=='0,2'
 assert not set(PAIR).intersection({int(g) for r in queue['active'].values() for g in r.get('gpus',[r['gpu']])})
 assert time.time()-queue['time']<60
 assert all(not set(PAIR).intersection(p) for p in pool.get('judge_gpu_pairs',[]))
def idle():
 raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 used={r.split(',')[0].strip() for r in raw.splitlines() if r.strip()}
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
 cards={int(a[0]):{'uuid':a[1],'memory_mib':int(a[2])} for line in raw.splitlines() if line.strip() and (a:=[x.strip() for x in line.split(',')])}
 return all(cards[g]['uuid'] not in used and cards[g]['memory_mib']<1024 for g in PAIR),{g:cards[g] for g in PAIR}
def checks():
 import copy
 pool={'gpus':[1,3,4,5,6,7],'reserved_for_judge_pair':PAIR};queue={'time':time.time(),'active':{}}
 bridge={'passed':True,'ordinary_token_exact':True,'ordinary_scores_exact':True};watch={'passed':True};a={'returncode':0,'visible':'0'};b={'returncode':0,'visible':'0,2'};case=[pool,queue,bridge,watch,a,b]
 guards(*case);n=1
 for i,key,value in [(0,'gpus',[0,1]),(0,'reserved_for_judge_pair',[6,7]),(1,'active',{'0':{'gpu':0}}),(1,'time',0),(2,'ordinary_token_exact',False),(4,'returncode',1),(5,'visible','6,7')]:
  alt=copy.deepcopy(case);alt[i][key]=value
  try:guards(*alt)
  except AssertionError:n+=1
  else:raise AssertionError(('Unsafe guard accepted',i,key,value))
 dump(E/'root_pair_activation_cpu_checks.json',{'passed':True,'checks':n,'time':time.time(),'source_sha256':sha(Path(__file__))});print(n,'checks passed')
def main():
 if '--check' in sys.argv:checks();return
 lock=(E/'root_pair_activation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 evidence=[E/x for x in ['pair_probe_pass.json','pair_probe_watch_complete.json','baseline_probe_exit.json','pair_probe_exit.json']]
 while True:
  pending=[p.name for p in evidence if not p.exists()]
  dump(E/'root_pair_activation_status.json',{'state':'waiting','time':time.time(),'pid':os.getpid(),'pending':pending,'pair':PAIR})
  if pending:time.sleep(15);continue
  bridge,watch,a,b=map(read,evidence);poolpath=B/'gpu_pool.json';pool=read(poolpath);queue=read(B/'queue_status.json');guards(pool,queue,bridge,watch,a,b)
  assert bridge['wrapper_sha256']==sha(ROOT/'experiment/review_strength_sweep/score_two_gpu.py')
  assert bridge['probe_sha256']==sha(ROOT/'experiment/review_strength_sweep/judge_pair_probe.py')
  assert all(p.stat().st_mtime>=pool['judge_two_gpu_probe_reservation']['time'] for p in evidence)
  first,physical1=idle()
  if not first:time.sleep(15);continue
  time.sleep(15)
  oldhash=sha(poolpath);pool=read(poolpath);queue=read(B/'queue_status.json');guards(pool,queue,bridge,watch,a,b)
  second,physical2=idle()
  if not second:continue
  if sha(poolpath)!=oldhash:continue
  before=dict(pool);pool['judge_gpu_pairs']=pool.get('judge_gpu_pairs',[])+[PAIR]
  pool['judge_pair_activation']={'time':time.time(),'pair':PAIR,'source':str(Path(__file__)),'bridge_sha256':sha(evidence[0]),'authorization':'Root-authorized resource-only handoff after user requested continuation and all8 GPUs'}
  dump(poolpath,pool)
  result={'state':'activated','time':time.time(),'pid':os.getpid(),'pair':PAIR,'before':before,'after':pool,'physical_idle_observations':[physical1,physical2],'evidence_sha256':{str(p):sha(p) for p in evidence},'source_sha256':sha(Path(__file__))}
  dump(E/'root_pair_activation_complete.json',result);dump(E/'root_pair_activation_status.json',result);print('PAIR0,2 ACTIVATED',flush=True);return
if __name__=='__main__':main()
