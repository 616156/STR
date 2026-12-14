"""Training-matched two-order label scoring on disjoint same-source test data."""
import math
import sys
import time
from transfer_runtime import *


def check_label_scoring(s, source_rows):
    """Dev-only engineering check of alpha1 payload and saved probability formulas."""
    payload=load_control(s,'CAA',s.seed,1)
    data=source_rows[:2]
    result=s.core.mcq_eval(s.t,s.m,s.c,data,batch=8)
    assert len(result)==len(data)
    for row in result:
        odds=row['log_odds'];assert len(odds)==2 and all(math.isfinite(x) for x in odds)
        probs=[1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x)) for x in odds]
        assert abs(sum(probs)/2-row['U'])<2e-6
        assert row['hard_preference']==sum(x>0 for x in odds)/2
    assert abs(payload['physical_norm']/payload['raw_CAA_physical_norm']-1)<2e-5
    s.c.vector=None
    return dict(status='PASS',model=s.key,task=s.task,which=s.which,seed=s.seed,n=len(data),
        payload=payload,results=result,batch=8,no_target_test_inputs=True,
        scoring='Unmodified legacy mcq_eval; probabilities averaged across both option orders')


def evaluate(s,config,split='test'):
    assert config['which']==s.which and (s.which=='T' or config['seed']==s.seed)
    assert config['alpha']==(0 if config['method']=='off' else 1)
    payload=load_control(s,config['method'],config['seed'],config['alpha'])
    destination=s.runtime.base/'target_evaluations'/s.key/s.task/split/config['control_id']
    source=s.out/'data'/f'target_{split}.jsonl';dataset=rows(source)
    assert len({r['id'] for r in dataset})==len(dataset)
    source_files=[Path(__file__).resolve(),CODE/'transfer_runtime.py',CODE/'target_worker.py']
    source_files += [Path(sys.modules[name].__file__).resolve() for name in ('core','model','common','transcoder','spec') if name in sys.modules]
    ident=dict(config=config,payload=payload,source_data_sha256=sha(source),protocol_sha256=sha(s.out/'protocol.json'),
        runtime_source_sha256={str(p):sha(p) for p in source_files},batch=8,
        target_scoring='Legacy whole-label likelihood; probability and hard preference averaged over both option orders',
        same_source_heldout=True)
    complete=destination/'complete.json'
    if complete.exists():
        existing=read(complete);assert existing['identity']==ident and sha(destination/'target.jsonl')==existing['predictions_sha256'];return existing
    destination.mkdir(parents=True,exist_ok=True);dump(destination/'input_identity.json',ident);start=time.time()
    output=s.core.mcq_eval(s.t,s.m,s.c,dataset,batch=8)
    counts={}
    for row in output:counts[row['cluster']]=counts.get(row['cluster'],0)+1
    for row,source_row in zip(output,dataset):
        weight=1/len(counts)/counts[row['cluster']]
        if 'weight' in source_row:row['source_full_test_weight']=source_row['weight']
        row['weight']=weight
        assert len(row['log_odds'])==2 and all(math.isfinite(x) for x in row['log_odds'])
        assert 0<=row['U']<=1 and row['hard_preference'] in (0.,.5,1.)
        row.update(config=config,model=s.key,task=s.task,control_id=config['control_id'],
            source_data_sha256=ident['source_data_sha256'],control_payload_sha256=digest(payload))
    summary=dict(n=len(output),n_clusters=len(counts),U=sum(r['weight']*r['U'] for r in output),
        hard_preference=sum(r['weight']*r['hard_preference'] for r in output),
        U_item_mean=sum(r['U'] for r in output)/len(output),
        hard_preference_item_mean=sum(r['hard_preference'] for r in output)/len(output),
        primary_aggregation='equal underlying-question cluster means within the fixed pilot subset')
    assert [r['id'] for r in output]==[r['id'] for r in dataset]
    write_rows(destination/'target.jsonl',output)
    result=dict(identity=ident,summary=summary,predictions_sha256=sha(destination/'target.jsonl'),seconds=time.time()-start,
        TC_retraining=False,control_retraining=False,
        backbone_and_TC_frozen=all(not p.requires_grad and p.grad is None for p in s.m.parameters()))
    assert result['backbone_and_TC_frozen'];dump(complete,result)
    print('TARGET_COMPLETE',s.key,s.task,config['control_id'],split,json.dumps(summary),result['seconds'],flush=True)
    return result
