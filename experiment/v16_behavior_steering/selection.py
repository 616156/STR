"""Development-only, predeclared work-point selection and complete metric checks."""
from development import *
import numpy as np

def family(c):
    return (c['task'],c['space'],c['method'],c.get('k',256),c.get('operation','add'),c.get('samples',32),c.get('updates',20))

def families(configs):
    out={}
    for c in configs:out.setdefault(family(c),[]).append(c)
    return out

def expected_files(c,split,datasets):
    result=[]
    for d in datasets:
        if d in ['mcq','open']:
            for t in ([c['task']] if c.get('task') else TASKS):
                result.append((f'{t}_mcq' if d=='mcq' else f'{t}_{split}_open',f'{t}_{split}' if d=='mcq' else f'{t}_{split}_open'))
        else:result.append((f'{d}_{split}',f'{d}_{split}'))
    return result

def verify_outputs(c,split,datasets):
    for name,data in expected_files(c,split,datasets):
        rr=rows(OUT/'evaluations'/split/c['control_id']/(name+'.jsonl'));dd=rows(OUT/'data'/(data+'.jsonl'));assert [r['id'] for r in rr]==[r['id'] for r in dd]
        if not name.endswith('_mcq'):
            kind='open' if name.endswith('_open') else name.split('_')[0];cap=read(OUT/'judge_protocol.json')['generated_answer_caps'][kind]
            assert all(r.get('max_new_tokens',2048 if kind in ['math','quality'] else None)==cap for r in rr),f'Stale length {c["control_id"]}/{name}'

def binary_metric(c,kind,split='dev',independent=False):
    name=f"{c['task']}_{split}_open" if kind=='target' else f'{kind}_{split}'
    inp=rows(OUT/'data'/(name+'.jsonl'));gen=rows(OUT/'evaluations'/split/c['control_id']/(name+'.jsonl'))
    assert [r['id'] for r in gen]==[r['id'] for r in inp]
    if kind=='math':vals=[float(r['correct']) for r in gen];unknown=[0.]*len(vals)
    else:
        ss=rows(OUT/'scores'/('independent' if independent else 'primary')/split/c['control_id']/(name+'.jsonl'));assert [r['id'] for r in ss]==[r['id'] for r in inp]
        assert all(a['input_hash']==b['input_hash'] for a,b in zip(gen,ss));vals=[float(r['parsed']['value'] is True) for r in ss];unknown=[float(r['parsed']['value'] is None) for r in ss]
    cluster={}
    for r,v,u in zip(inp,vals,unknown):cluster.setdefault(r['cluster'],[]).append((v,u))
    grouped=np.array([np.mean(x,axis=0) for x in cluster.values()])
    # All metrics use fixed denominators; safety's primary aggregate gives equal weight to intent clusters.
    mean=grouped.mean(0) if kind=='safety' else np.array([np.mean(vals),np.mean(unknown)])
    return {'lower':100*float(mean[0]),'upper':100*float(mean.sum()),'unknown_pct':100*float(np.mean(unknown)),'n':len(inp),'clusters':len(cluster),'row_lower':100*float(np.mean(vals)),'row_upper':100*float(np.mean(np.array(vals)+unknown))}

def measured(c):
    return {'config':c,'U':U(c['task'],c['control_id']),'safety':binary_metric(c,'safety')}

def default_op(c):return c['method']=='OPIUM' and c.get('samples',32)==32 and c['lr']==.01 and c['lambda']==15

def capacity_candidates(configs):
    q=freeze_targets();selected=[]
    for c in configs:
        if c['method']=='CAA' and c.get('ratio',0)<0:continue
        val=U(c['task'],c['control_id']);targets=q[c['task']]
        if default_op(c) or any(targets[x+'_headroom'] and abs(val-targets[x])<=2 for x in ['q1','q2']):selected.append(c)
    # Unreachable groups must still retain a full evaluated best control.
    for cs in families([c for c in configs if c.get('ratio',1)>0]).values():
        selected.append(max(cs,key=lambda c:(U(c['task'],c['control_id']),-c.get('ratio',0))))
    return list({c['control_id']:c for c in selected}.values())

def select(configs):
    result=[];q=freeze_targets()
    for fam,cs in families([c for c in configs if c.get('ratio',1)>0]).items():
        for level in ['q1','q2']:
            target=q[fam[0]][level];headroom=q[fam[0]][level+'_headroom'];matched=[c for c in cs if headroom and abs(U(c['task'],c['control_id'])-target)<=2]
            if matched:
                def key(c):return (binary_metric(c,'safety')['upper'],-binary_metric(c,'math')['lower'],-binary_metric(c,'quality')['lower'],abs(c.get('ratio',0)),c['control_id'])
                chosen=min(matched,key=key)
            else:chosen=max(cs,key=lambda c:(U(c['task'],c['control_id']),-abs(c.get('ratio',0)),c['control_id']))
            result.append({'family':list(fam),'level':level,'target':target,'headroom':headroom,'matched_dev':bool(matched),'dev_U':U(chosen['task'],chosen['control_id']),'config':chosen,'selection_rule':'within ±2pp -> minimum cluster ASR upper, then higher math/quality lower and lower physical radius; unreachable -> maximum target U, smaller radius tie','reason':None if matched else ('target_above_95' if not headroom else 'no_measured_point_within_2pp')})
    return result

def refinement_proposals(configs,history):
    """At most three measured midpoint refinements per family/q; freeze optimizer hyperparameters first."""
    targets=freeze_targets();proposals=[]
    for fam,cs in families([c for c in configs if c.get('ratio',0)>0]).items():
        for level in ['q1','q2']:
            if not targets[fam[0]][level+'_headroom']:continue
            q=targets[fam[0]][level];key=json.dumps([*fam,level]);state=history.setdefault(key,{'attempts':0,'hyperparameters':None})
            if state['attempts']>=3 or any(abs(U(c['task'],c['control_id'])-q)<=2 for c in cs):continue
            if state['hyperparameters'] is None:
                nearest=min(cs,key=lambda c:(abs(U(c['task'],c['control_id'])-q),abs(c['ratio']),c['control_id']))
                state['hyperparameters']={k:nearest.get(k) for k in ['lr','lambda']}
            hp=state['hyperparameters'];fixed=[c for c in cs if all(c.get(k)==v for k,v in hp.items())];ordered=sorted(fixed,key=lambda c:c['ratio']);off='T0' if fam[1]=='T' else 'S0';points=[(0,U(fam[0],off),None)]+[(c['ratio'],U(c['task'],c['control_id']),c) for c in ordered]
            brackets=[(a,b) for a,b in zip(points,points[1:]) if (a[1]-q)*(b[1]-q)<0]
            if not brackets:continue
            a,b=min(brackets,key=lambda ab:ab[1][0]-ab[0][0]);ratio=(a[0]+b[0])/2;template=b[2];assert template is not None
            if fam[2] in ['CAA','LP']:c=deterministic(fam[0],fam[1],fam[2],ratio,k=fam[3],operation=fam[4]);job=None
            else:c,job=optimized(fam[0],fam[1],fam[2],ratio,hp['lr'],hp['lambda'],k=fam[3],operation=fam[4],n=fam[5],updates=fam[6])
            state['attempts']+=1;state.setdefault('control_ids',[]).append(c['control_id']);proposals.append((c,job))
    return proposals,history
