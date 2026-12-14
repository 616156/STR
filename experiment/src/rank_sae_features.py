from __future__ import annotations
import json,time
import numpy as np
import torch
from .sae_data import prompt

def dump(path,obj):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
    temp.replace(path)

def discover(runner,samples,cfg,out):
    cache=out/'candidates.jsonl'
    if cache.exists(): return [json.loads(l) for l in cache.read_text().splitlines()]
    c=cfg['candidate_search']; zs=[]; json_last=[]; plain_last=[]; error=energy=0.; l0=[]
    started=time.monotonic()
    for s in samples:
        h=runner.capture(prompt(s,cfg=cfg),c['scale_last_n'])
        with torch.no_grad():
            z=runner.sae.encode(h); recon=runner.sae.decode(z)
            error+=float((h-recon).square().sum()); energy+=float(h.square().sum())
            zs.append(z.cpu().numpy()); json_last.append(z[-1].cpu().numpy()); l0.extend((z>0).sum(-1).cpu().tolist())
            plain_last.append(runner.sae.encode(runner.capture(prompt(s,'plain',cfg=cfg),1))[0].cpu().numpy())
    z=np.concatenate(zs); counts=(z>0).sum(0); reliable=counts>=c['min_positive_positions']
    scales=np.zeros(runner.sae.width)
    for j in np.flatnonzero(reliable): scales[j]=np.quantile(z[z[:,j]>0,j],c['scale_positive_quantile'])
    diag={'sample_positions':len(z),'relative_reconstruction_mse':error/energy,'mean_l0':float(np.mean(l0)),
          'zero_activation_feature_fraction':float(np.mean(counts==0)),'reliable_features':int(reliable.sum()),
          'excluded_unreliable_features':int((~reliable).sum()),'scale_positions':c['scale_positions'],
          'seconds':time.monotonic()-started}
    dump(out/'sae_compatibility.json',diag)
    co=cfg['compatibility']
    if not (diag['relative_reconstruction_mse']<co['max_relative_reconstruction_mse'] and co['min_mean_l0']<=diag['mean_l0']<=co['max_mean_l0']):
        raise RuntimeError('SAE activation compatibility gate failed; inspect diagnostics')
    np.savez_compressed(out/'activation_statistics.npz',positive_counts=counts,scales=scales,frequency=counts/len(z),json_mean=np.mean(json_last,0),plain_mean=np.mean(plain_last,0))
    print('SAE compatibility',diag,flush=True)
    # Gradient sum is evaluated independently on each completion, with causal shift.
    gradients=[]; scores=[]
    for i,s in enumerate(samples):
        js,g,_=runner.completion_score(prompt(s,cfg=cfg),'{"answer":"'+s.answer+'"}',gradient=True)
        ps,gp,_=runner.completion_score(prompt(s,cfg=cfg),s.answer,gradient=True)
        gradients.append(g-gp); scores.append({'sample_id':s.id,'json_mean_logp':js,'plain_mean_logp':ps,'difference':js-ps})
        if (i+1)%4==0: print(f'gradient {i+1}/{len(samples)}',flush=True)
    dump(out/'teacher_forcing_scores.json',scores)
    gs=torch.stack(gradients)
    ranks=(runner.sae.W_dec @ gs.mean(0)).cpu().numpy()*scales
    ids=np.flatnonzero(reliable)
    if len(ids)<max(c['random'],c['gradient']): raise RuntimeError('Too few scale-reliable features for declared candidate budgets')
    # Top three gradient candidates selected on discovery only. Check five questions.
    top=sorted(ids,key=lambda j:(-ranks[j],int(j)))[:c['finite_difference']['features']]
    checks=[]; fd=c['finite_difference']
    for i,s in enumerate(samples[:fd['questions']]):
        for j in top:
            values=[]
            for sign in [-1,1]:
                ic={'feature':int(j),'alpha':sign*fd['epsilon'],'scale':float(scales[j]),'position':'prompt_and_generation','mode':'add'}
                sj,_,_=runner.completion_score(prompt(s,cfg=cfg),'{"answer":"'+s.answer+'"}',ic)
                sp,_,_=runner.completion_score(prompt(s,cfg=cfg),s.answer,ic)
                values.append(sj-sp)
            observed=(values[1]-values[0])/(2*fd['epsilon'])
            predicted=float(torch.dot(gs[i],runner.sae.W_dec[j]))*scales[j]
            passed=abs(observed-predicted)<=fd['atol']+fd['rtol']*abs(predicted)
            checks.append({'sample_id':s.id,'feature':int(j),'predicted':predicted,'finite_difference':observed,'absolute_error':abs(observed-predicted),'passed':bool(passed)})
    dump(out/'finite_difference.json',{'epsilon':fd['epsilon'],'checks':checks,'passed':all(r['passed'] for r in checks)})
    if not all(r['passed'] for r in checks): raise RuntimeError('Gradient finite difference check failed')
    orders={
        'gradient':sorted(ids,key=lambda j:(-ranks[j],int(j))),
        'high_activation':sorted(ids,key=lambda j:(-np.mean(json_last,0)[j],int(j))),
        'activation_difference':sorted(ids,key=lambda j:(-(np.mean(json_last,0)-np.mean(plain_last,0))[j],int(j)))}
    rng=np.random.default_rng(cfg['seed']); stratified=np.array_split(np.array(sorted(ids,key=lambda j:counts[j])),4)
    for bucket in stratified: rng.shuffle(bucket)
    orders['random']=[int(j) for tup in __import__('itertools').zip_longest(*stratified) for j in tup if j is not None]
    candidates={}
    for source,order in orders.items():
        for rank,j in enumerate(order[:c[source]]):
            j=int(j)
            if j not in candidates:
                candidates[j]={'feature':j,'sources':[],'source_ranks':{},'scale':float(scales[j]),'positive_count':int(counts[j]),
                    'frequency':float(counts[j]/len(z)),'gradient_score':float(ranks[j]),'json_mean_activation':float(np.mean(json_last,0)[j]),
                    'plain_mean_activation':float(np.mean(plain_last,0)[j]),'perturbation_norm_alpha1':float(runner.sae.W_dec[j].norm())*float(scales[j])}
            candidates[j]['sources'].append(source); candidates[j]['source_ranks'][source]=rank+1
    result=list(candidates.values())
    cache.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))
    dump(out/'candidate_source_orders.json',{k:[int(j) for j in v[:c[k]]] for k,v in orders.items()})
    return result
