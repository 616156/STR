"""Synchronous cluster bootstrap; undefined denominators are never filtered out."""
import numpy as np
from .v6_faithfulness_metrics import harm_upper
CS=['U','N','O','D1','D2'];METHODS=['A','B','C','D']
CONTRASTS={'D-B':np.array([0,-1,0,1]),'C-A':np.array([-1,0,1,0]),'D-C (K2)':np.array([0,0,-1,1]),'B-A (K1)':np.array([-1,1,0,0]),'interaction':np.array([1,-1,-1,1])}

def interval(point,values):
    invalid=~np.isfinite(values);rate=float(invalid.mean())
    return dict(estimate=float(point) if np.isfinite(point) else None,ci95=None if invalid.any() else np.quantile(values,[.025,.975]).tolist(),undefined_draws=int(invalid.sum()),undefined_fraction=rate,interval_status='不可可靠估计：存在无定义重采样' if invalid.any() else '可估计')

def statistics(base,pred,reps=10000,seed=20260913):
    ids=[x['sample_id'] for x in base];assert len(ids)==len(set(ids))
    assert all([x['sample_id'] for x in pred[m]]==ids for m in METHODS)
    gids=list(dict.fromkeys(x['group_id'] for x in base));index={g:i for i,g in enumerate(gids)};n=len(gids)
    rng=np.random.default_rng(seed);draw=rng.integers(n,size=(reps,n));weights=np.zeros((reps,n),dtype=np.int32)
    np.add.at(weights,(np.repeat(np.arange(reps),n),draw.ravel()),1)
    allstats={};hpoints=[];hboots=[]
    def store(key,point,boots):
        allstats[key]=dict(methods={m:interval(point[i],boots[i]) for i,m in enumerate(METHODS)},contrasts={})
        for name,coef in CONTRASTS.items():
            active=np.flatnonzero(coef);v=sum(coef[i]*boots[i] for i in active);p=sum(coef[i]*point[i] for i in active)
            allstats[key]['contrasts'][name]=interval(p,v)
    for c in CS:
        idx=[i for i,x in enumerate(base) if x['condition']==c]
        for metric in ['EM','F1','H','Repair','pure_F','budget','abnormal','EM_gain']:
            values=np.zeros((4,n));den=np.zeros(n)
            for i in idx:
                b=base[i];g=index[b['group_id']]
                eligible=bool(b['em']) if metric=='H' else not b['em'] if metric=='Repair' else True
                den[g]+=int(eligible)
                for j,m in enumerate(METHODS):
                    r=pred[m][i]
                    val={'EM':bool(r['em']),'F1':r['f1'],'H':not r['em'],'Repair':bool(r['em']),'pure_F':r['normalized_answer']!=b['normalized_answer'],'budget':r['stop_reason']=='budget','abnormal':r['abnormal'],'EM_gain':int(bool(r['em']))-int(bool(b['em']))}[metric]
                    values[j,g]+=float(val)*eligible
            denom=weights@den
            with np.errstate(divide='ignore',invalid='ignore'):
                point=values.sum(1)/den.sum();boot=(values@weights.T)/denom[None,:]
            store(f'{c}.{metric}',point,boot)
            if metric=='H':
                for j,m in enumerate(METHODS):allstats[f'{c}.{metric}']['methods'][m].update(harms=int(values[j].sum()),baseline_correct=int(den.sum()),one_sided_exact_upper95=harm_upper(int(values[j].sum()),int(den.sum())))
                if c!='U':hpoints.append(point);hboots.append(boot)
    point=np.mean(hpoints,axis=0);boot=np.mean(hboots,axis=0);store('H_macro',point,boot)
    e=allstats['U.EM']['methods'];h=allstats['H_macro']['methods'];db=e['D']['estimate']-e['B']['estimate'];dc=e['D']['estimate']-e['C']['estimate']
    checks=dict(target_preserved=db>=-.02-1e-12 and dc>=-.02-1e-12 and allstats['U.EM_gain']['methods']['D']['estimate']>0,macro_protection=h['D']['estimate']<=h['C']['estimate']-.03+1e-12 and h['D']['estimate']<=h['B']['estimate']-.03+1e-12,negative_interaction=allstats['H_macro']['contrasts']['interaction']['estimate']<0,no_group_worsening_over_5pp=all(allstats[f'{c}.H']['methods']['D']['estimate']-allstats[f'{c}.H']['methods'][other]['estimate']<=.05+1e-12 for c in CS[1:] for other in ['B','C']))
    return dict(seed=seed,reps=reps,clusters=n,resampling='same question-group draws for all methods and all metrics; no undefined draws discarded',metrics=allstats,exploratory_checks=checks,exploratory_screen_pass=all(checks.values()),primary=dict(step=2000,eval_multiplier=2))
