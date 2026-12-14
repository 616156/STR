"""CPU tests for transactional tail GPU ownership, never touches live controls."""
from pathlib import Path
import copy,json,tempfile,time
import review_gpu_rebalance as r
checks=[]
with tempfile.TemporaryDirectory(prefix='review_tail_') as tmp:
    base=Path(tmp);paths=r.controls(base);cp,ck=paths['capability'];sp,sk=paths['strength']
    st=base/'capability_preservation/resilient_scheduler_status.json'
    ledger=base/'capability_preservation/automatic_recovery_ledger.json'
    tail=base/'gpu_tail_handoffs.json';done={'capability':False,'strength':False}
    def reset():
        tail.unlink(missing_ok=True);(base/'gpu_rebalance_state.json').unlink(missing_ok=True)
        r.dump(cp,{'allowed_gpus':[4,5,6,7]});r.dump(sp,{'gpus':[0,1,2,3]});r.dump(ledger,{'jobs':{}})
        s={'time':time.time(),'total_jobs':63,'complete_jobs':60,'coexist':False,'allowed_gpus':[4,5,6,7],
           'failures':[],'quarantined_jobs':[],'scheduled_automatic_retries':0,'adopted_workers':[],
           'launched_workers':[{'pid':g+100,'gpu':g,'job':{'model':'example','which':'S','seed':g,'phase':'matched'}} for g in [4,5,6]]}
        r.dump(st,s);return s
    def step(free={7},completion=done):return r.step(base,free,completion)
    def untouched():assert r.read(cp)[ck]==[4,5,6,7] and r.read(sp)[sk]==[0,1,2,3]
    for name,change in [('queued work',lambda s:s.update(complete_jobs=59)),('stale status',lambda s:s.update(time=time.time()-61)),('retry pending',lambda s:s.update(scheduled_automatic_retries=1)),('failure',lambda s:s.update(failures=[{'error':'failure'}])),('quarantine',lambda s:s.update(quarantined_jobs=['job'])),('duplicate active job',lambda s:s['launched_workers'][1].update(job=s['launched_workers'][0]['job'])),('still-active card',lambda s:s['launched_workers'][0].update(gpu=7)),('control not acknowledged',lambda s:s.update(allowed_gpus=[4,5,6]))]:
        s=reset();change(s);r.dump(st,s);step();untouched();checks.append(name+' blocks donation')
    reset();ledger.unlink();step();untouched();checks.append('missing recovery ledger blocks donation')
    reset();r.dump(ledger,{'jobs':{'x':{'integrity_attention':True}}});step();untouched();checks.append('integrity attention blocks donation')
    reset();step(set());untouched();checks.append('physical activity blocks donation')
    s=reset();assert step()['status']=='tail_waiting_donor_ack';assert r.read(cp)[ck]==[4,5,6] and r.read(sp)[sk]==[0,1,2,3]
    assert step()['status']=='tail_waiting_donor_ack';checks.append('release first; never receive before scheduler acknowledgement')
    s['allowed_gpus']=[4,5,6];r.dump(st,s);assert step()['status']=='tail_transferred';assert r.read(sp)[sk]==[0,1,2,3,7];checks.append('acknowledged idle card committed')
    s['complete_jobs']=61;s['launched_workers']=s['launched_workers'][:2];s['time']=time.time();r.dump(st,s)
    assert step({6})['status']=='tail_waiting_donor_ack';s['allowed_gpus']=[4,5];r.dump(st,s)
    assert step({6})['status']=='tail_transferred';assert len(r.read(tail)['history'])==2;checks.append('multiple sequential donations while receiver uses prior card')
    assert step({4,5},{'capability':True,'strength':False})['status']=='transferred';assert r.read(cp)[ck]==[] and r.read(sp)[sk]==list(range(8));checks.append('original full-completion transfer hands off remaining cards')
    s=reset();step();s['allowed_gpus']=[4,5,6];r.dump(st,s)
    assert step()['status']=='tail_transferred';saved=r.read(tail);transaction=saved['history'].pop();saved.update(active=transaction,status='awaiting_donor_ack');r.dump(tail,saved)
    assert step(set())['transfer']['recovered_committed_handoff'];checks.append('crash after receiver write reconciled even when receiving GPU is now busy')
    reset();step();assert step({7},{'capability':False,'strength':True})['status']=='tail_cancelled';untouched();checks.append('receiver completion before commit returns idle allocation to donor')
    reset();step();assert step({7},{'capability':True,'strength':False})['status']=='tail_transferred';checks.append('finished donor no longer needs live acknowledgement')
    reset();step();s=r.read(st);s['time']=time.time()-100;r.dump(st,s)
    assert step()['status']=='tail_waiting_fresh_drained_healthy_queue';assert r.read(sp)[sk]==[0,1,2,3];checks.append('stale scheduler after release cannot grant receiving access')
result={'passed':True,'CPU_only':True,'checks':checks,'time':time.time()}
r.dump(r.BASE/'gpu_tail_handoff_cpu_checks.json',result);print(json.dumps(result,indent=2))
