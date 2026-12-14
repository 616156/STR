"""Conditional V3 shared-versus-per-question reachability; never a deployment model."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
import yaml
from .run_sae_line_v3 import Experiment,dump,save
from .behavior_objective_v2 import weighted_objective
from .train_behavior_sae import read
from .sae_line_v3_metrics import evaluate_rows,distribution
from .prepare_behavior_training import log

def decide(out,cfg):
    summaries={name:read(out/name/'summary.json') for name in ['A1','A2','A3']}
    conditions={n:{'high_train_F':s['plateau']['high_final_F'],'plateau':s['plateau']['plateau']} for n,s in summaries.items()}
    eligible=all(v['high_train_F'] and v['plateau'] for v in conditions.values())
    candidates=[e for s in summaries.values() for e in s['evaluations'] if e['train']['J']>=.95]
    order={'A1':0,'A2':1,'A3':2}
    reference=min(candidates,key=lambda e:(e['train']['F'],e['step'],order[e['arm']])) if candidates else None
    result={'eligible_by_A':eligible,'conditions':conditions,'reference':None if reference is None else {'arm':reference['arm'],'step':reference['step'],'train_J':reference['train']['J'],'train_F':reference['train']['F']},'executed':False,'uses_dev_for_selection':False}
    if not eligible:result['reason']='Not all A branches show both high training F and the preregistered plateau; do not diagnose shared capacity from an unconverged or successful branch.';return result
    if reference is None:result['reason']='No reference with training J>=95%; format failure must be addressed first.';return result
    branch=summaries[reference['arm']];last=[e for e in branch['evaluations'] if e['step'] in cfg['C']['persistent_check_steps']]
    wrong=[{r['sample_id'] for r in e['train']['transitions'] if r['changed']} for e in last]
    good=[{r['sample_id'] for r in e['train']['transitions'] if not r['changed'] and r['format_valid']} for e in last]
    persistent=sorted(set.intersection(*wrong));retained=sorted(set.intersection(*good));rng=np.random.default_rng(cfg['C']['seed'])
    n=min(cfg['C']['max_each_category'],len(persistent),len(retained))
    result.update(persistent_error_pool=persistent,persistent_good_pool=retained)
    if not n:result['reason']='No balanced persistent-error/retained set; error rotation or insufficient persistent controls.';return result
    result.update(selected_errors=rng.choice(persistent,n,replace=False).tolist(),selected_retained=rng.choice(retained,n,replace=False).tolist(),ready=True,reason='High training F and plateau in every A branch; fixed training-only case selection.')
    return result

class BoundedVector(torch.nn.Module):
    def __init__(self,initial,radius):super().__init__();self.vector=torch.nn.Parameter(initial.clone());self.radius=radius
    def delta(self,h,c,mode='clamp',u=1.):return self.vector.expand_as(h.float())*u
    @torch.no_grad()
    def project(self):self.vector.mul_(min(1.,self.radius/float(self.vector.norm().clamp_min(1e-12))))
    def trainable_state(self):return {'vector':self.vector.detach().cpu().clone()}

def run(out,cfg):
    decision=decide(out,cfg);dump(out/'C_decision.json',decision)
    if not decision.get('ready'):log('C skipped: '+decision['reason']);return decision
    exp=Experiment(cfg,out);exp.assert_inputs();reference=decision['reference'];sub=exp.subset();sub.load_trainable_state(torch.load(out/reference['arm']/f'weights_step{reference["step"]}.pt',map_location=exp.runner.device,weights_only=True))
    trajectories=read(out/reference['arm']/f'train_step{reference["step"]}.json')
    norms=[e['delta_norm'] for r in trajectories for e in r['intervention_events'] if e['kind']=='prefill'];radius=float(np.quantile(norms,cfg['C']['radius_quantile']))
    d=sub.decoder[0].detach();initial=d/d.norm()*min(radius,exp.c*float(d.norm()))
    lookup={r['sample_id']:i for i,r in enumerate(exp.refs)};ids=decision['selected_errors']+decision['selected_retained'];idx=[lookup[x] for x in ids];base=[exp.base['train'][i] for i in idx]
    folder=out/'C';folder.mkdir(exist_ok=True);dump(folder/'selection.json',dict(**decision,radius=radius,radius_source='q90 of all 128 reference training last-prompt actual delta norms',initial_norm=float(initial.norm())))
    before=exp.runner.weight_fingerprint();results={};started=time.monotonic()
    def train_vector(indices,name):
        torch.manual_seed(cfg['seed']);v=BoundedVector(initial,radius);opt=torch.optim.AdamW(v.parameters(),lr=cfg['C']['learning_rate'],weight_decay=0);history=[]
        for step in range(1,cfg['C']['updates']+1):
            opt.zero_grad();lossvalue=0.
            for at in range(0,len(indices),4):
                rows=[exp.refs[j] for j in indices[at:at+4]];_,terms,_=exp.teacher_logits(v,rows,1.)
                loss=weighted_objective(terms,exp.weights);(loss*len(rows)/len(indices)).backward();lossvalue+=float(loss.detach())*len(rows)/len(indices)
            grad=torch.nn.utils.clip_grad_norm_(v.parameters(),1.);opt.step();v.project()
            history.append({'step':step,'loss':lossvalue,'gradient_norm':float(grad),'vector_norm':float(v.vector.norm().detach()),'per_question_exposures':step})
        save(folder/f'{name}.pt',v.trainable_state());dump(folder/f'{name}_history.json',history)
        raw=exp.generate(v,[exp.base['train'][j] for j in indices],1.);dump(folder/f'{name}_generation.json',raw)
        return raw
    shared=train_vector(idx,'shared');individual=[]
    for position,j in enumerate(idx):individual+=train_vector([j],f'individual_{position:02d}');log(f'C individual {position+1}/{len(idx)} complete')
    for name,raw in [('shared',shared),('individual',individual)]:
        metrics=evaluate_rows(base,raw,cfg['seed']);metrics['strict_JSON_and_a0_count']=sum(r['format_valid'] and r['parsed_answer']==b['parsed_answer'] for r,b in zip(raw,base));results[name]=metrics
    after=exp.runner.weight_fingerprint();assert before==after
    summary={'results':results,'radius':radius,'questions':len(idx),'exposures_per_question_per_controller':cfg['C']['updates'],'shared_parameter_count':int(initial.numel()),'individual_total_parameter_count':len(idx)*int(initial.numel()),'shared_updates':cfg['C']['updates'],'individual_total_updates':len(idx)*cfg['C']['updates'],'shared_gradient_normalization':'mean over fixed full diagnostic batch','individual_gradient_normalization':'one question per independent optimizer update','elapsed_seconds':time.monotonic()-started,'frozen_exact':True,'deployable':False,'formal_test_accessed':False}
    dump(folder/'summary.json',summary);decision.update(executed=True,summary_path=str(folder/'summary.json'));dump(out/'C_decision.json',decision);return decision

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--config',default='experiment/configs/sae_line_v3_diagnostics.yaml');a=p.parse_args();run(Path(a.out),yaml.safe_load(Path(a.config).read_text()))
