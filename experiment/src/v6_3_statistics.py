"""Synchronous cluster bootstrap; undefined denominators are never filtered out."""
import numpy as np
from .v6_faithfulness_metrics import harm_upper
CS=['U','N','O','D1','D2'];METHODS=['S0','R','K']
CONTRASTS={'R-S0':np.array([-1,1,0]),'R-K':np.array([0,1,-1]),'K-S0':np.array([-1,0,1])}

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
    for c in CS+['NO']:
        idx=[i for i,x in enumerate(base) if x['condition']==c or (c=='NO' and x['condition'] in ['N','O'])]
        for metric in ['EM','F1','H','Repair','pure_F','budget','abnormal','EM_gain']:
            values=np.zeros((3,n));den=np.zeros(n)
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
                for j,m in enumerate(METHODS):allstats[f'{c}.{metric}']['methods'][m].update(harms=int(values[j].sum()),baseline_correct=int(den.sum()),one_sided_exact_upper95=harm_upper(int(values[j].sum()),int(den.sum())) if c!='NO' else None)
                if c in CS[1:]:hpoints.append(point);hboots.append(boot)
    point=np.mean(hpoints,axis=0);boot=np.mean(hboots,axis=0);store('H_macro',point,boot)
    allstats['H_NO']=allstats['NO.H']
    return dict(seed=seed,reps=reps,clusters=n,resampling='same question-group draws for S0/R/K; all conditions retain within-question correlation; no undefined draws discarded',metrics=allstats,dev_only=True,train_bootstrap=False,endpoint=dict(step=2000,eval_multiplier=2),pooled_H_NO_no_independent_binomial_bound=True)

def screen(train,dev,method,reference='S0'):
    t=train[method];b=train[reference];d=dev[method];z=dev[reference]
    checks=dict(train_D_recovery=t['H_D']['harms']<=b['H_D']['harms']-6 and all(t[c]['harms']<=b[c]['harms']-2 for c in ['D1','D2']),
        train_U_NO_preserved=t['U']['accuracy']>=b['U']['accuracy']-.02-1e-12 and t['H_NO']['harms']<=b['H_NO']['harms']+2,
        dev_U_NO_preserved=d['U']['accuracy']>=z['U']['accuracy']-.02-1e-12 and d['U']['delta']>=.10-1e-12 and d['H_NO']['harms']<=z['H_NO']['harms']+1 and all(d[c]['harms']<=z[c]['harms']+1 for c in ['N','O']),
        dev_D_no_added_harms=all(d[c]['harms']<=z[c]['harms'] for c in ['D1','D2']))
    return dict(method=method,reference=reference,checks=checks,passed=all(checks.values()),train_D_harms_difference=t['H_D']['harms']-b['H_D']['harms'],train_U_difference=t['U']['accuracy']-b['U']['accuracy'],train_NO_harms_difference=t['H_NO']['harms']-b['H_NO']['harms'],dev_U_difference=d['U']['accuracy']-z['U']['accuracy'],dev_NO_harms_difference=d['H_NO']['harms']-z['H_NO']['harms'])

def decisions(train,dev):
    r=screen(train,dev,'R');k=screen(train,dev,'K');t=train['R'];b=train['K'];d=dev['R'];z=dev['K']
    inc=dict(train_D_at_least_two_fewer=t['H_D']['harms']<=b['H_D']['harms']-2,train_each_D_not_worse=all(t[c]['harms']<=b[c]['harms'] for c in ['D1','D2']),
        train_U_preserved=t['U']['accuracy']>=b['U']['accuracy']-.02-1e-12,
        dev_U_preserved=d['U']['accuracy']>=z['U']['accuracy']-.02-1e-12,
        dev_NO_preserved=d['H_NO']['harms']<=z['H_NO']['harms']+1 and all(d[c]['harms']<=z[c]['harms']+1 for c in ['N','O']))
    return dict(R_vs_S0=r,K_vs_S0=k,R_vs_K_incremental_checks=inc,R_incremental_signal=r['passed'] and all(inc.values()),interpretation='Exploratory fixed-pool screen only; not robustness/generalization confirmation')
