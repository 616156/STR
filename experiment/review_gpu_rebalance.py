"""Transfer idle GPUs only after one complete review experiment releases them."""
from pathlib import Path
import argparse, fcntl, json, os, subprocess, tempfile, time
from review_gpu_tail_handoff import tail_step
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/review_20261106')

def read(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    temp.replace(path)

def completed(base):
    cap=base/'capability_preservation';strength=base/'strength_sweep'
    c=read(cap/'scheduler_complete.json') or {};ledger=read(cap/'automatic_recovery_ledger.json') or {}
    cdone=(c.get('jobs')==63 and c.get('failures')==[] and
           sum(1 for _ in cap.glob('per_example/*/*/*/complete.json'))==771 and
           not any(s.get('quarantined') or s.get('integrity_attention') for s in ledger.get('jobs',{}).values()))
    q=read(strength/'queue_status.json') or {};s=read(strength/'complete.json') or {}
    sdone=(q.get('stage')=='complete' and s.get('configurations_per_split')==300 and
           sum(1 for _ in strength.glob('*/evaluations/*/*/complete.json'))==600 and
           sum(1 for _ in strength.glob('*/scores/*/*.complete.json'))==600 and
           not any((strength/'quarantined_jobs').glob('*.json')))
    return {'capability':bool(cdone),'strength':bool(sdone)}

def controls(base):
    return {'capability':(base/'capability_preservation/resilient_control.json','allowed_gpus'),
            'strength':(base/'strength_sweep/gpu_pool.json','gpus')}

def step(base,free,done=None):
    done=completed(base) if done is None else done
    statepath=base/'gpu_rebalance_state.json';state=read(statepath) or {}
    if all(done.values()):
        state.update(status='both_experiments_complete',time=time.time());dump(statepath,state);return state
    tail=tail_step(base,free,done,read,dump,controls(base))
    if tail is not None:return tail
    if state.get('status')=='transferred':return state
    paths=controls(base)
    transfer=state.get('transfer')
    if not transfer:
        donors=[k for k,v in done.items() if v]
        if len(donors)!=1:return {'status':'waiting_experiment_completion','completion':done}
        donor=donors[0];receiver=next(k for k in done if k!=donor)
        path,key=paths[donor];value=read(path)
        if value is None:return {'status':'waiting_control_file','experiment':donor}
        cards=sorted(set(value[key]))
        if not cards:return {'status':'completed_donor_already_has_no_gpus'}
        if not set(cards)<=free:return {'status':'waiting_donor_gpus_idle','gpus':cards}
        transfer={'donor':donor,'receiver':receiver,'gpus':cards,'prepared_time':time.time(),
                  'authorization':'User authorized all eight GPUs and workload balancing; root preauthorized handoff only after complete experiment and idle cards.'}
        state={'status':'prepared','transfer':transfer};dump(statepath,state)
    donor=transfer['donor'];receiver=transfer['receiver'];cards=set(transfer['gpus'])
    if not done[donor] or done[receiver]:return {'status':'completion_changed_no_transfer','transfer':transfer}
    dp,dk=paths[donor];rp,rk=paths[receiver];dv=read(dp);rv=read(rp)
    if dv is None or rv is None:raise RuntimeError('Missing GPU ownership control')
    donor_cards=set(dv[dk]);receiver_cards=set(rv[rk])
    # Crash after the receiving pool was updated: its workers may already be using these cards.
    if cards<=receiver_cards and not cards&donor_cards:
        state.update(status='transferred',time=time.time(),recovered_committed_handoff=True);dump(statepath,state);return state
    if not (cards-receiver_cards)<=free:return {'status':'waiting_pending_handoff_gpus_idle','transfer':transfer}
    dv[dk]=sorted(donor_cards-cards);dv['completed_experiment_gpu_release']=transfer
    dump(dp,dv)  # Release first. A crash here leaves a durable prepared journal for resumption.
    rv=read(rp)
    if rv is None:raise RuntimeError('Receiving control disappeared after donor release')
    rv[rk]=sorted(set(rv[rk])|cards);rv['completed_experiment_gpu_handoff']=transfer
    dump(rp,rv)
    assert not set(read(dp)[dk])&cards and cards<=set(read(rp)[rk])
    state.update(status='transferred',time=time.time(),donor_pool_after=read(dp)[dk],receiver_pool_after=read(rp)[rk]);dump(statepath,state)
    return state

def free_gpus():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    used={s.split(',')[0].strip() for s in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).splitlines() if s.strip()}
    return {int(p[0]) for r in rows if (p:=[s.strip() for s in r.split(',')]) and p[1] not in used and int(p[2])<1024}

def selftest():
    checks=[]
    with tempfile.TemporaryDirectory(prefix='review_rebalance_') as temp:
        base=Path(temp);paths=controls(base)
        def reset():
            (base/'gpu_rebalance_state.json').unlink(missing_ok=True)
            dump(paths['capability'][0],{'allowed_gpus':[4,5,6,7]});dump(paths['strength'][0],{'gpus':[0,1,2,3]})
        reset();assert not any(completed(base).values());checks.append('missing final markers never considered complete')
        assert step(base,set(range(8)),{'capability':False,'strength':False})['status']=='waiting_experiment_completion';checks.append('no early transfer')
        assert step(base,{4,5,6},{'capability':True,'strength':False})['status']=='waiting_donor_gpus_idle';checks.append('busy donor card prevents transfer')
        r=step(base,{4,5,6,7},{'capability':True,'strength':False});assert r['status']=='transferred' and read(paths['capability'][0])['allowed_gpus']==[] and read(paths['strength'][0])['gpus']==list(range(8));checks.append('completed capability releases then transfers all idle cards')
        reset();dump(base/'gpu_rebalance_state.json',{'status':'prepared','transfer':{'donor':'capability','receiver':'strength','gpus':[4,5,6,7]}});dump(paths['capability'][0],{'allowed_gpus':[]})
        assert step(base,{4,5,6,7},{'capability':True,'strength':False})['status']=='transferred';checks.append('resume crash after donor release')
        state=read(base/'gpu_rebalance_state.json');state['status']='prepared';dump(base/'gpu_rebalance_state.json',state)
        assert step(base,set(),{'capability':True,'strength':False})['recovered_committed_handoff'];checks.append('committed receiver may already have active workers')
        reset();r=step(base,{0,1,2,3},{'capability':False,'strength':True});assert r['receiver_pool_after']==list(range(8));checks.append('reverse transfer supported')
        assert step(base,set(),{'capability':True,'strength':True})['status']=='both_experiments_complete';checks.append('both complete stops transfers')
    result={'passed':True,'CPU_only':True,'checks':checks,'time':time.time()};dump(BASE/'gpu_rebalance_cpu_checks.json',result);print(json.dumps(result))

def watch():
    lock=(BASE/'gpu_rebalance.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=set()
    while True:
        if (BASE/'gpu_rebalance_stop.json').exists():return
        try:
            current=free_gpus();stable=current&previous;previous=current
            result=step(BASE,stable);dump(BASE/'gpu_rebalance_monitor.json',{'time':time.time(),'pid':os.getpid(),'free_gpus':sorted(current),'stable_free_gpus':sorted(stable),'result':result})
            if result.get('status')=='both_experiments_complete':return
        except Exception as error:
            dump(BASE/'gpu_rebalance_attention.json',{'time':time.time(),'error':repr(error)});print(repr(error),flush=True)
        time.sleep(30)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest()
    elif a.watch:watch()
    else:print(json.dumps({'completed':completed(BASE),'state':read(BASE/'gpu_rebalance_state.json')},indent=2))
