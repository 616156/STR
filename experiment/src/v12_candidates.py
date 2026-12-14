"""SSV-inspired paired-output/context probes, with frozen SAE and no OR/dev."""
import os,math
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np, torch
from .v12_common import *
from .v12_sae import SAE
from .v8_model import V8Runner

def extract():
    r=V8Runner(cfg(),32,8);ss={l:SAE(out()/f'sae/layer{l}/selected.npz',r.device) for l in cfg()['layers']};latest={};handles=[]
    for l in ss:
        def hook(m,a,o,l=l):latest[l]=(o[0] if isinstance(o,tuple) else o).detach()[0]
        handles.append(r.model.model.layers[l].register_forward_hook(hook))
    result={l:[] for l in ss}
    with torch.no_grad():
        for x in data('train_pilot'):
            p=r.encode(x['prompt']);targets=[('baseline',x['baseline_tokens'])]
            if x['condition']=='R':targets.append(('reference',r.target(x['reference_answer'])))
            for kind,y in targets:
                r.model.model(input_ids=torch.tensor([p+y[:-1]],device=r.device),use_cache=False)
                for l,sae in ss.items():
                    h=latest[l][len(p)-1:len(p)-1+min(32,len(y))].float();z=sae.encode(h);rec=sae.decode(z)
                    result[l].append(dict(sample_id=x['sample_id'],condition=x['condition'],topic=x.get('topic','unknown'),kind=kind,cluster_id=x['cluster_id'],context=z[0].cpu(),output=z[1:8].mean(0).cpu(),hidden_output=h[1:8].mean(0).cpu(),prompt_norm2=float(h[0].square().sum()),rec_sqerr=float((rec-h).square().sum()),hidden_sqsum=float(h.square().sum()),hidden_sum=h.sum(0).cpu(),positions=len(h),l0=(z>0).sum(-1).cpu()))
    for h in handles:h.remove()
    for l,rr in result.items():
        path=out()/f'candidates/layer{l}';path.mkdir(parents=True,exist_ok=True);torch.save(rr,path/'activations.pt')
        diagnostics={}
        for g in ['R','K','G','H']:
            sub=[x for x in rr if x['condition']==g];n=sum(x['positions'] for x in sub);hs=sum(x['hidden_sum'] for x in sub);den=sum(x['hidden_sqsum'] for x in sub)-float(hs.square().sum())/n
            diagnostics[g]=dict(tokens=n,trajectories=len(sub),fvu=sum(x['rec_sqerr'] for x in sub)/den,l0_median=float(torch.cat([x['l0'] for x in sub]).float().median()),scope='first32 answer prediction positions on engineering training requests; not independent fidelity validation')
        dump(path/'group_fidelity.json',diagnostics)
    log('All three-layer pilot activations saved')

def discover(layer):
    from sklearn.feature_selection import f_classif
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    path=out()/f'candidates/layer{layer}';rr=torch.load(path/'activations.pt',weights_only=True,map_location='cpu');sae=SAE(out()/f'sae/layer{layer}/selected.npz')
    act=torch.zeros(16384,device='cuda');a=np.load(out()/f'replay/eval_layer{layer}.npy',mmap_mode='r')
    with torch.no_grad():
        for i in range(0,len(a),256):act+=(sae.encode(torch.tensor(np.array(a[i:i+256]),device='cuda'))>0).sum(0)
    eligible=np.where(act.cpu().numpy()/len(a)>=.001)[0];rankings={};diagnostics={}
    for name in ['output','context']:
        sub=[x for x in rr if (x['condition']=='R' if name=='output' else x['kind']=='baseline' and x['condition'] in ['R','K','H'])]
        X=np.stack([x[name].numpy() for x in sub]);y=np.array([int(x['kind']=='reference') if name=='output' else int(x['condition']=='R') for x in sub]);clusters=np.array([x['cluster_id'] for x in sub]);topics=np.array([x['topic'] for x in sub]);rng=np.random.default_rng(1200)
        def subset_fit(ix):
            # Feature filtering and standardization fit ONLY on the training fold.
            f,_=f_classif(X[ix][:,eligible],y[ix]);fi=eligible[np.argsort(-np.nan_to_num(f,nan=-1,posinf=1e30),kind='stable')[:128]]
            sc=StandardScaler().fit(X[ix][:,fi]);m=LogisticRegression(C=1,max_iter=2000,random_state=1200).fit(sc.transform(X[ix][:,fi]),y[ix]);return fi,sc,m
        scores=np.zeros(16384);used=[];unique=np.unique(clusters)
        for k in range(20):
            picked=rng.choice(unique,size=max(2,math.ceil(.8*len(unique))),replace=False);ix=np.where(np.isin(clusters,picked))[0]
            if len(np.unique(y[ix]))<2:continue
            fi,sc,m=subset_fit(ix);weights=np.abs(m.coef_[0]);local=np.argsort(-weights,kind='stable');scores[fi[local]]+=np.arange(len(fi),0,-1);used.append(fi.tolist())
        ranking=sorted(eligible.tolist(),key=lambda j:(-scores[j],j));rankings[name]=ranking
        folds=[]
        for topic in np.unique(topics):
            tr=np.where(topics!=topic)[0];te=np.where(topics==topic)[0]
            if len(np.unique(y[tr]))<2 or len(np.unique(y[te]))<2:continue
            fi,sc,m=subset_fit(tr);au=float(roc_auc_score(y[te],m.decision_function(sc.transform(X[te][:,fi]))));folds.append(dict(topic=topic,n=len(te),auroc=au))
        diagnostics[name]=dict(n=len(y),clusters=len(unique),bootstrap_probes=len(used),heldout_topic_folds=folds,heldout_mean_auroc=float(np.mean([x['auroc'] for x in folds])) if folds else None,context_cv_note='No valid cross-topic two-class folds => null; source/group separability is not claimed as semantic generalization.',ranking=ranking[:128])
    pool=[]
    for k in range(64):
        for name in ['output','context']:
            j=rankings[name][k]
            if j not in pool:pool.append(j)
    k=64
    while len(pool)<128 and k<len(eligible):
        for name in ['output','context']:
            j=rankings[name][k]
            if j not in pool:pool.append(j)
            if len(pool)==128:break
        k+=1
    stat=[j for j in rankings['output'] if j in pool][:8]
    beta=.1*math.sqrt(np.mean([np.mean([x['prompt_norm2'] for x in rr if x['condition']==g and x['kind']=='baseline']) for g in ['R','K','G','H']]))
    dump(path/'selection.json',dict(status='PILOT_CANDIDATES_ONLY',layer=layer,pool=pool,pilot_pool=pool[:32],stat8=stat,beta=beta,active_features=len(eligible),active_threshold=.001,probes=diagnostics,reference_sae_sha=sha(out()/f'sae/layer{layer}/selected.npz')))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','discover']);p.add_argument('--layer',type=int);a=p.parse_args()
    if a.stage=='extract':extract()
    else:discover(a.layer)
