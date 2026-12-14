"""V6.4: preserve endpoint arithmetic; only erroneous D CE coefficient varies."""
import math,time,torch
def update(r,optimizer,batch,byid,baseline,method,step,cfg,total_steps):
    eta=cfg['conditions'][method]['d_repair_weight']
    assert eta in [0.,.25,.5,1.]
    lr=cfg['final_learning_rate']+.5*(cfg['learning_rate']-cfg['final_learning_rate'])*(1+math.cos(math.pi*(step-1)/max(1,total_steps-1)))
    for g in optimizer.param_groups:g['lr']=lr
    optimizer.zero_grad(set_to_none=True);before=r.d.detach().clone();parts={};tokens=0;kl_tokens=0;started=time.monotonic()
    protection=len(batch)-1
    for c,ids in batch.items():
        rows=[byid[x] for x in ids];weight=1. if c=='U' else 1/protection
        ce_total=0.;kl_total=0.;raw_total=0.;keep_total=0.;repair_total=0.;coeff_sum=0.;nonzero=0
        for start in range(0,len(rows),cfg['microbatch']):
            sub=rows[start:start+cfg['microbatch']];ce=r.ce(sub,multiplier=cfg["train_multiplier"])
            correct_ce=torch.tensor([bool(baseline[x['sample_id']]['em']) for x in sub],device=ce.device)
            if c=='U':
                coeff=torch.ones_like(ce);loss=weight*ce.sum()/len(rows);weighted=ce
            else:
                if c in ['N','O'] or eta==0.:coeff=correct_ce.to(ce.dtype)
                elif eta==1.:coeff=torch.ones_like(ce)
                else:
                    ri=correct_ce.to(ce.dtype);coeff=ri+eta*(1-ri)
                weighted=ce*coeff;loss=weight*weighted.sum()/len(rows)
            loss.backward()
            raw_total+=float(ce.detach().sum())/len(rows)
            keep_total+=float(ce.detach()[correct_ce].sum())/len(rows)
            repair_total+=float(ce.detach()[~correct_ce].sum())/len(rows)
            coeff_sum+=float(coeff.sum());nonzero+=int((coeff>0).sum())
            ce_total+=float(weighted.detach().sum())/len(rows)
            tokens+=sum(len(r.encode(x['prompt']))+len(r.target(x['answers'][0]))-1 for x in sub)
        if cfg['lambda_kl'] > 0 and c!='U':
            correct=[x for x in rows if baseline[x['sample_id']]['em'] and baseline[x['sample_id']]['completed_normally']]
            for start in range(0,len(correct),cfg['microbatch']):
                sub=correct[start:start+cfg['microbatch']];kl=r.kl(sub,baseline,multiplier=cfg["train_multiplier"])
                (cfg['lambda_kl']*weight*kl.sum()/len(rows)).backward();kl_total+=float(kl.detach().sum())/len(rows)
                kl_tokens+=2*sum(len(r.encode(x['prompt']))+len(baseline[x['sample_id']]['generated_token_ids'])-1 for x in sub)
        parts[c]={'ce':ce_total,'ce_unweighted':raw_total,'keep_ce_common':keep_total,'repair_ce_common':repair_total,'kl':kl_total,'weight':weight,'presented':len(rows),'nonzero_ce_coefficients':nonzero,'ce_coefficient_sum':coeff_sum,'r':sum(bool(baseline[x['sample_id']]['em']) for x in rows),'q':sum(bool(baseline[x['sample_id']]['em'] and baseline[x['sample_id']]['completed_normally']) for x in rows)}
    grad=float(torch.nn.utils.clip_grad_norm_([r.d],1.));assert math.isfinite(grad)
    optimizer.step()
    with torch.no_grad():r.d.div_(r.d.norm())
    assert torch.isfinite(r.d).all() and all(p.grad is None and not p.requires_grad for p in r.model.parameters())
    return dict(d_repair_weight=eta,step=step,learning_rate=lr,loss=sum(v['weight']*(v['ce']+cfg['lambda_kl']*v['kl']) for v in parts.values()),terms=parts,gradient_norm=grad,clip_triggered=grad>1.,clip_scale=min(1.,1./(grad+1e-6)),
        update_norm=float((r.d-before).norm()),direction_norm=float(r.d.norm()),adam_step=int(optimizer.state[r.d]['step']),ce_input_tokens=tokens,kl_both_branches_input_tokens=kl_tokens,train_multiplier=cfg["train_multiplier"],seconds=time.monotonic()-started)
