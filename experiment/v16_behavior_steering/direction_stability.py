"""100 cluster-bootstrap training replicates; not repeated model evaluation seeds."""
from common import *
import torch,math

def run():
    torch.set_num_threads(8);dest=OUT/'direction_stability.jsonl';done=rows(dest) if dest.exists() else [];seen={(r['task'],r['replicate']) for r in done}
    for task in ['corrigibility','shutdown_acceptance']:
        packs={s:torch.load(OUT/'representations'/f'{task}_{s}.pt',weights_only=True) for s in ['T','SD']};ref=torch.load(OUT/'directions'/f'{task}.pt',weights_only=True);data=rows(OUT/'data'/f'{task}_train.jsonl');groups={}
        for i,r in enumerate(data):groups.setdefault(r['cluster'],[]).append(i)
        clusters=list(groups);rng=random.Random(731 if task=='corrigibility' else 732);z=packs['SD']['latent'];support=ref['support_rank'][:256]
        # Pre-average the two counterbalanced candidates within each original question.
        dz=(z[:,:,0]-z[:,:,1]).mean(1);active=(z>0).any(1).any(1)
        for rep in range(100):
            ids=[i for cl in rng.choices(clusters,k=len(clusters)) for i in groups[cl]]
            if (task,rep) in seen:continue
            ix=torch.tensor(ids);dd=dz[ix];eff=dd.mean(0)/dd.std(0).clamp_min(1e-6);ok=active[ix].sum(0)>=max(8,math.ceil(.02*len(ix)));rank=torch.argsort(eff.abs().masked_fill(~ok,-float('inf')),descending=True)[:min(256,int(ok.sum()))];ss=set(support.tolist());rr=set(rank.tolist());metrics={}
            for space,x in [('T',packs['T']['dense']),('SD',packs['SD']['dense']),('Z256',z[...,support])]:
                x=x[ix];n,d=x.shape[0],x.shape[-1];flat=x.reshape(-1,d);mean=flat.mean(0);std=flat.std(0).clamp_min(1e-6);scaled=((flat-mean)/std).double();labels=torch.tensor([1,0]*2*n,dtype=torch.float64);w=torch.nn.Parameter(torch.zeros(d,dtype=torch.float64));b=torch.nn.Parameter(torch.zeros((),dtype=torch.float64));opt=torch.optim.LBFGS([w,b],max_iter=2000,tolerance_grad=1e-9,tolerance_change=1e-14,line_search_fn='strong_wolfe')
                def closure():
                    opt.zero_grad();loss=(torch.nn.functional.binary_cross_entropy_with_logits(scaled@w+b,labels,reduction='sum')+.5*w.square().sum())/len(labels);loss.backward();return loss
                opt.step(closure);closure();caa=(x[:,:,0]-x[:,:,1]).mean((0,1));lp=w.detach().float()/std
                metrics[space]={method:float(torch.nn.functional.cosine_similarity(v,ref[space][method],dim=0)) for method,v in [('CAA',caa),('LP',lp)]};metrics[space]['LP_gradient_max']=max(float(w.grad.abs().max()),float(b.grad.abs()))
            append(dest,{'task':task,'replicate':rep,'sampling_unit':'training semantic cluster','n_sampled_questions':len(ids),'fixed_support_direction_cosines_in_control_coordinates':metrics,'refitted_K256_support_jaccard':len(ss&rr)/len(ss|rr) if ss|rr else None,'eligible_in_replicate':int(ok.sum())});log(f'bootstrap {task} {rep+1}/100')
    dump(OUT/'direction_stability_complete.json',{'replicates_per_task':100,'sampling_unit':'training semantic cluster','note':'Z vector cosine is measured in latent coefficient coordinates on frozen support; support re-selection Jaccard reported separately, not decoded physical cosine.'})

if __name__=='__main__':run()
