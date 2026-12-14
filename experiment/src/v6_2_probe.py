"""Common keep/repair losses and strategy-specific gradients on a fixed train probe."""
import copy,time
import torch
from .v6_faithfulness_metrics import read,dump
from .v6_faithfulness_model import log,save
from .run_v6_1_strength_alignment import rng,restore,equal,CS

def probe(r,rows,base,cfg,method,path,opt=None):
    if path.with_suffix('.json').exists():return read(path.with_suffix('.json'))
    state=rng();d=r.d.detach().clone();oldgrad=None if r.d.grad is None else r.d.grad.clone();optstate=copy.deepcopy(opt.state_dict()) if opt else None
    prior=r.stage;r.stage='probe';began=time.monotonic();keys=['U','keep','repair','P_full','K','P_actual']
    vectors={k:torch.zeros_like(r.d) for k in keys};parts={};lu=0.
    for c in CS:
        subset=[x for x in rows if x['condition']==c];n=len(subset);assert n
        terms=dict(n=n,r=sum(bool(base[x['sample_id']]['em']) for x in subset),q=sum(bool(base[x['sample_id']]['em'] and base[x['sample_id']]['completed_normally']) for x in subset),CE_full=0.,keep=0.,repair=0.,KL=0.,CE_actual=0.,keep_actual=0.,repair_actual=0.)
        group={k:torch.zeros_like(r.d) for k in ['keep','repair','P_full','P_actual','K']}
        for i in range(0,n,cfg['microbatch']):
            sub=subset[i:i+cfg['microbatch']];ce=r.ce(sub,multiplier=2);w=1. if c=='U' else .25
            full=w*ce.sum()/n
            if c=='U':
                vectors['U']+=torch.autograd.grad(full,r.d)[0].detach();lu+=float(full.detach());terms['CE_full']+=float(full.detach());terms['CE_actual']+=float(full.detach());continue
            ri=torch.tensor([bool(base[x['sample_id']]['em']) for x in sub],device=ce.device,dtype=ce.dtype)
            keep=w*(ce*ri).sum()/n;repair=w*(ce*(1-ri)).sum()/n
            for k,loss in [('P_full',full),('keep',keep),('repair',repair)]:group[k]+=torch.autograd.grad(loss,r.d,retain_graph=True)[0].detach()
            actual=full if method=='F' else keep if method=='S' else w*(ce*cfg['schedule_weights'][c]).sum()/n
            group['P_actual']+=torch.autograd.grad(actual,r.d)[0].detach()
            terms['CE_full']+=float(full.detach());terms['keep']+=float(keep.detach());terms['repair']+=float(repair.detach());terms['CE_actual']+=float(actual.detach())
            terms['keep_actual']+=float(keep.detach())*(cfg['schedule_weights'][c] if method=='W' else 1.)
            terms['repair_actual']+=float(repair.detach())*(0. if method=='S' else cfg['schedule_weights'][c] if method=='W' else 1.)
        if c!='U':
            eligible=[x for x in subset if base[x['sample_id']]['em'] and base[x['sample_id']]['completed_normally']]
            for i in range(0,len(eligible),cfg['microbatch']):
                loss=.25*r.kl(eligible[i:i+cfg['microbatch']],base,multiplier=2).sum()/n
                group['K']+=torch.autograd.grad(loss,r.d)[0].detach();terms['KL']+=float(loss.detach())
            for k,g in group.items():vectors[k]+=g;vectors[c+'_'+k]=g
        parts[c]=terms
    vectors['CE_common']=vectors['U']+vectors['P_full'];vectors['CE_actual']=vectors['U']+vectors['P_actual'];vectors['total_actual']=vectors['CE_actual']+vectors['K'];vectors['keep_plus_K']=vectors['keep']+vectors['K']
    tangent={k:g-d*torch.dot(d,g) for k,g in vectors.items()};raw={k:float(g.norm()) for k,g in vectors.items()};tan={k:float(g.norm()) for k,g in tangent.items()};tol=cfg['probe_near_zero']
    def cos(a,b):return float(torch.dot(tangent[a],tangent[b])/(tan[a]*tan[b])) if min(tan[a],tan[b])>tol else None
    error=vectors['P_full']-vectors['keep']-vectors['repair'];loss_error=sum(parts[c]['CE_full']-parts[c]['keep']-parts[c]['repair'] for c in CS[1:])
    common={k:sum(parts[c][k] for c in CS[1:]) for k in ['keep','repair','KL','CE_full','CE_actual','keep_actual','repair_actual']}
    result=dict(method=method,probe_multiplier=2,L_U=lu,**common,parts=parts,raw_norms=raw,tangent_norms=tan,cos_U_keep=cos('U','keep'),cos_U_repair=cos('U','repair'),cos_keep_repair=cos('keep','repair'),cos_repair_keep_plus_K=cos('repair','keep_plus_K'),rho_K_actual_CE=tan['K']/tan['CE_actual'] if tan['CE_actual']>tol else None,full_vs_split_gradient_l2=float(error.norm()),full_vs_split_gradient_relative=float(error.norm())/raw['P_full'] if raw['P_full']>tol else None,full_vs_split_loss_abs=abs(loss_error),near_zero_threshold=tol,state_unchanged=True,seconds=time.monotonic()-began)
    assert equal(r.d,d) and equal(r.d.grad,oldgrad) and equal(rng(),state)
    if opt:assert equal(opt.state_dict(),optstate)
    assert all(torch.isfinite(g).all() for g in vectors.values());restore(state);r.stage=prior
    save(path.with_suffix('.pt'),dict(direction=d.cpu(),gradients={k:v.cpu() for k,v in vectors.items()},tangent_gradients={k:v.cpu() for k,v in tangent.items()}));dump(path.with_suffix('.json'),result)
    log(f'probe {method} conflict={result["cos_repair_keep_plus_K"]} split_rounding={result["full_vs_split_gradient_relative"]} seconds={result["seconds"]:.1f}');return result
