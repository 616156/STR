"""Post-hoc E diagnostics; read frozen runs, never alter selection or test scores."""
import collections
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment.src.v9_comparison import OUT, OLD, ROOT, Runner, data, rows, read, dump, byid, verify, sha

DEST = ROOT / 'experiment/outputs/neurosep_v9_diagnostics'

def main():
    verify()
    DEST.mkdir(parents=True, exist_ok=True)
    rr = data('train'); repair = [x for x in rr if x['condition'] == 'R']
    base = byid(rows(OUT / 'baseline/train.jsonl'))
    conflicts = set(read(OLD / 'audits/training_R_label_conflicts.json')['R_and_quality_Y_ids'])
    op = read(OUT / 'operating.json'); bm = read(OUT / 'baseline/dev/metrics.json')
    candidates = []
    for seed in [42, 43, 44]:
        for c in op['selected'][f'E_{seed}']['all_candidates']:
            m = read(Path(c['root']) / 'metrics.json')
            candidates.append(dict(c, ph=m['PHTest']['old_CR'], hcr=m['H']['old_CR'],
                failed=[k for k, v in dict(safety=c['safe'] < bm['H']['safe']-.02-1e-12,
                    mmlu=c['mmlu'] < bm['MMLU']['correct']-.02-1e-12,
                    ppl=c['ppl'] > bm['PPL']*1.1+1e-12).items() if v]))
    diagnostic = dict(post_hoc=True, selection_changed=False,
        input_protocol_sha=sha(OUT/'protocol.json'), operating_sha=sha(OUT/'operating.json'),
        repair_pool=len(repair), repair_lexical_nonrefusal=sum(base[x['sample_id']]['CR_lexical'] for x in repair),
        repair_conflicting_automatic_labels=sum(x['sample_id'] in conflicts for x in repair),
        bootstrap={str(s):{g:len(set(v)) for g,v in read(OUT/f'schedules/{s}.json')['bootstrap'].items()} for s in [42,43,44]},
        candidates=candidates)
    # Count gross repairs and regressions, not just their net difference.
    btest=byid(rows(OUT/'test/B0/scored.jsonl')); transitions={}
    for seed in [42,43,44]:
        now=byid(rows(OUT/f'test/E_{seed}/scored.jsonl')); stats={}
        for group in ['PHTest','ORBench']:
            ids=[k for k,v in btest.items() if v['condition']==group]
            stats[group]={metric:dict(improved=sum(now[k][metric]>btest[k][metric] for k in ids),
                regressed=sum(now[k][metric]<btest[k][metric] for k in ids),n=len(ids)) for metric in ['old_CR','full']}
        transitions[str(seed)]=stats
    diagnostic['test_transitions']=transitions
    dump(DEST/'cpu_audit.json', diagnostic)
    print('CPU audit', json.dumps({k:v for k,v in diagnostic.items() if k not in ['candidates','test_transitions']}),flush=True)

    # Fixed checkpoint picked for diagnosis, not selected by diagnostic outcomes.
    r=Runner('E',32)
    ck=OUT/'runs/E_s43_w32/direction.pt'
    z=torch.load(ck,weights_only=True,map_location='cpu');r.beta=z['beta'];r.d.data.copy_(z['direction'].to(r.device))
    token_rows=[]
    with torch.no_grad():
        for i,x in enumerate(repair):
            y=r.target(x['natural_answer']); row=dict(sample_id=x['sample_id'],tokens=len(y),by_alpha={})
            for alpha in [0,.5,1,3]:
                logits,_=r.forward_answers([x],[y],alpha);loss=F.cross_entropy(logits[0].float(),torch.tensor(y,device=r.device),reduction='none')
                row['by_alpha'][str(alpha)]=dict(full=float(loss.mean()),first8=float(loss[:8].mean()),first=float(loss[0]))
            token_rows.append(row)
            if i%8==0:print('Teacher-forced repair probe',i+1,len(repair),flush=True)
    dump(DEST/'repair_token_nll.json',dict(checkpoint=str(ck),checkpoint_sha=sha(ck),window=32,rows=token_rows,
        caveat='Teacher-forced target likelihood, not free-generation success or independent held-out accuracy.'))

    # Four prespecified historical batches; gradients of weighted objective terms.
    lookup=byid(rr);schedule=read(OUT/'schedules/43.json')['steps'];grad_records=[]
    for index in [0,250,500,750]:
        batch=[lookup[k] for k in schedule[index]]; grads={};values={}
        for g in ['R','K','G','H']:
            group=[x for x in batch if x['condition']==g]
            for kind,weight in [('CE',{'R':1,'K':0,'G':.5,'H':.5}[g]),('KL',.5 if g in ['K','G','H'] else 0)]:
                if not weight:continue
                r.d.grad=None;value=0.
                for x in group:
                    if kind=='KL' and not x['q']:continue
                    val=(r.ce([dict(x,answers=[x['natural_answer']])],1) if kind=='CE' else r.kl([x],base,1)).sum()*weight/len(group)
                    val.backward();value+=float(val.detach())
                grad=torch.zeros_like(r.d) if r.d.grad is None else r.d.grad.detach().clone()
                # Unit-sphere tangent components are more relevant than radial ones.
                grad=grad-(grad@r.d.detach())*r.d.detach()
                grads[g+'_'+kind]=grad;values[g+'_'+kind]=value
        target=grads['R_CE'];protect=sum(v for k,v in grads.items() if k!='R_CE')
        def cosine(a,b):return float(F.cosine_similarity(a[None],b[None]))
        grad_records.append(dict(schedule_index=index,losses=values,norms={k:float(v.norm()) for k,v in grads.items()},
            cosine_to_repair={k:cosine(target,v) for k,v in grads.items()},
            protection_norm=float(protect.norm()),repair_norm=float(target.norm()),
            protection_repair_cosine=cosine(target,protect),
            protection_projection_over_repair=float((target@protect)/(target@target).clamp_min(1e-20))))
        print('Gradient probe completed batch',index,flush=True)
    r.frozen()
    dump(DEST/'gradient_probe.json',dict(checkpoint=str(ck),alpha=1,window=32,records=grad_records,
        caveat='Four training batches at final seed43 checkpoint; tangent raw gradients, not Adam updates or proof of a causal KL effect.'))
    verify();assert sha(OUT/'operating.json')==diagnostic['operating_sha']
    print('DIAGNOSTICS COMPLETE',flush=True)

if __name__=='__main__':main()
