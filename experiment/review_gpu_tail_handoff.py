"""CPU-only transactional donation of idle capability GPUs after its queue drains."""
import time

def status_info(base, read, now):
    s=read(base/'capability_preservation/resilient_scheduler_status.json') or {}
    if not 0<=now-s.get('time',0)<60 or s.get('total_jobs')!=63 or s.get('coexist',True):
        return None
    if any(k not in s for k in ['failures','quarantined_jobs','scheduled_automatic_retries']):
        return None
    if any(s.get(k) for k in ['failures','quarantined_jobs','scheduled_automatic_retries']):
        return None
    ledger=read(base/'capability_preservation/automatic_recovery_ledger.json')
    if not isinstance(ledger,dict) or not isinstance(ledger.get('jobs'),dict):
        return None
    if any(j.get('quarantined') or j.get('integrity_attention') for j in ledger.get('jobs',{}).values()):
        return None
    workers=s.get('adopted_workers',[])+s.get('launched_workers',[])
    keys=[]; gpus=[]; pids=[]
    try:
        for worker in workers:
            job=worker.get('job') or worker['arguments']
            keys.append(tuple(job[k] for k in ['model','which','seed','phase']))
            gpus.append(int(worker['gpu']));pids.append(int(worker['pid']))
    except (KeyError,TypeError,ValueError):
        return None
    if len(set(keys))!=len(keys) or len(set(pids))!=len(pids) or len(set(gpus))!=len(gpus):
        return None
    # Any still-queued job, retry, duplicate active record, or double-counted exit blocks release.
    if s.get('complete_jobs',-1)+len(keys)!=63:
        return None
    return {'status':s,'active_gpus':set(gpus),'keys':keys}

def tail_step(base, free, done, read, dump, paths):
    statepath=base/'gpu_tail_handoffs.json'
    state=read(statepath) or {'history':[]}
    transfer=state.get('active')
    dp,dk=paths['capability'];rp,rk=paths['strength']
    donor=read(dp);receiver=read(rp)
    if donor is None or receiver is None:
        return None if not transfer else {'status':'tail_waiting_control_files'}
    now=time.time();info=status_info(base,read,now)
    if not transfer:
        if done['capability'] or done['strength'] or info is None:
            return None
        donor_cards=set(donor[dk]);receiver_cards=set(receiver[rk])
        if set(info['status'].get('allowed_gpus',[]))!=donor_cards:
            return None
        if donor_cards & receiver_cards:
            raise RuntimeError('Overlapping GPU ownership before tail donation')
        cards=sorted((donor_cards-info['active_gpus']) & free)
        if not cards or not info['active_gpus'] or not info['active_gpus']<=donor_cards:
            return None
        transfer={'donor':'capability','receiver':'strength','gpus':cards,
                  'prepared_time':now,'complete_jobs':info['status']['complete_jobs'],
                  'active_job_keys':[list(k) for k in info['keys']],
                  'donor_run_id':info['status'].get('run_id'),
                  'authorization':'User authorized all 8 GPUs and workload balancing; only idle cards after all remaining capability jobs are running, with donor acknowledgement before receiver launch.'}
        state['active']=transfer;state['status']='prepared';dump(statepath,state)
    cards=set(transfer['gpus']);donor_cards=set(donor[dk]);receiver_cards=set(receiver[rk])
    if cards<=receiver_cards and not cards&donor_cards:
        transfer.update(committed_time=now,recovered_committed_handoff=True)
        state['history'].append(transfer);state['active']=None;state['status']='transferred';dump(statepath,state)
        return {'status':'tail_transferred','transfer':transfer}
    if cards&receiver_cards:
        raise RuntimeError('Partial or overlapping tail receiving allocation')
    if done['strength']:
        if not cards<=free:
            return {'status':'tail_waiting_idle_before_cancel','transfer':transfer}
        donor[dk]=sorted(donor_cards|cards);dump(dp,donor)
        transfer.update(cancelled_time=now,reason='receiving experiment finished before commit; allocation returned to capability')
        state['history'].append(transfer);state['active']=None;state['status']='cancelled';dump(statepath,state)
        return {'status':'tail_cancelled','transfer':transfer}
    if not cards<=free:
        return {'status':'tail_waiting_cards_idle','transfer':transfer}
    if not done['capability'] and info is None:
        return {'status':'tail_waiting_fresh_drained_healthy_queue','transfer':transfer}
    if info is not None and cards&info['active_gpus']:
        return {'status':'tail_waiting_donor_workers_exit','transfer':transfer}
    if cards&donor_cards:
        donor[dk]=sorted(donor_cards-cards)
        donor['tail_gpu_release']=transfer
        dump(dp,donor)
        state['status']='awaiting_donor_ack';state['released_time']=now;dump(statepath,state)
        return {'status':'tail_waiting_donor_ack','transfer':transfer}
    # Removal from a control file is not enough: the live scheduler must observe it.
    if not done['capability']:
        acknowledged=set(info['status'].get('allowed_gpus',[]))
        if acknowledged!=set(donor[dk]) or cards&acknowledged:
            return {'status':'tail_waiting_donor_ack','transfer':transfer}
    receiver=read(rp);donor=read(dp)
    if cards&set(donor[dk]):
        raise RuntimeError('Donor reclaimed cards before tail commit')
    receiver[rk]=sorted(set(receiver[rk])|cards)
    receiver['tail_gpu_handoff']=transfer;dump(rp,receiver)
    transfer.update(committed_time=now,acknowledged_donor_pool=donor[dk],receiver_pool=receiver[rk])
    state['history'].append(transfer);state['active']=None;state['status']='transferred';dump(statepath,state)
    return {'status':'tail_transferred','transfer':transfer}
