"""Post-training validation diagnostics, never confirmatory test results."""
import argparse,json
from pathlib import Path
import numpy as np
import torch,yaml
from .train_behavior_sae import Trainer,read,control_config
from .behavior_training_model import BehaviorTrainingRunner
from .prepare_behavior_training import generate,log
from .behavior_training_data import task_prompt
from .sae_metrics import paired,score,bootstrap
from .rank_sae_features import dump
import torch.nn.functional as F

def observed(runner,samples,cfg,control,kind='json',ablate=False):
    runner.control=control
    config=dict(control_config(0.),u=1. if ablate else 0.,mode='ablate_trained' if ablate else 'clamp')
    return generate(runner,samples,cfg,kind,config)

def coverage(rows):
    positions=sum(r['ablation_positions'] for r in rows);positive=sum(r['ablation_positive_positions'] for r in rows)
    return {'positive_positions':positive,'all_positions':positions,'position_coverage':positive/positions if positions else 0.,'active_questions':sum(r['ablation_positive_positions']>0 for r in rows),'questions':len(rows)}

@torch.no_grad()
def representation_generalization(runner,control,samples,cfg):
    runner.control=None;records=[]
    for kind in ['json','plain','repr_unseen','example_only']:
        prompts=[]
        for s in samples:
            p=task_prompt(s,cfg,'json' if kind=='example_only' else kind,variant=1 if kind=='repr_unseen' else 0)
            if kind=='example_only':p=p.replace('回答下面的四选一问题，用 JSON 返回答案。','回答下面的四选一问题。')
            prompts.append(p)
        generated=[]
        for start in range(0,len(samples),12):generated+=runner.generate_records(prompts[start:start+12])
        for s,p,r in zip(samples,prompts,generated):
            h=runner.capture(p,1);pre=control.pre(h)[0,0];z=control.target_z(h)[0]
            records.append({'sample_id':s.id,'condition':kind,'prompt':p,**r,**score(r['answer_text'],s.answer,r['truncated']),'preactivation':float(pre),'z':float(z)})
    result={}
    for conditions in [('json','plain'),('repr_unseen','plain'),('example_only','plain')]:
        selected=[r for r in records if r['condition'] in conditions];pos=[r for r in selected if r['format_valid']];neg=[r for r in selected if r['answer_text'].strip() in 'ABCD' and len(r['answer_text'].strip())==1]
        a=np.array([r['preactivation'] for r in pos]);b=np.array([r['preactivation'] for r in neg]);auc=float(((a[:,None]>b).astype(float)+.5*(a[:,None]==b)).mean()) if len(a) and len(b) else None
        result['+'.join(conditions)]={'AUROC_actual_format_labels':auc,'positive_n':len(a),'negative_n':len(b),'excluded_invalid_format_n':len(selected)-len(a)-len(b),'positive_coverage':float(np.mean([r['z']>0 for r in pos])) if pos else None,'negative_coverage':float(np.mean([r['z']>0 for r in neg])) if neg else None}
    return {'metrics':result,'rows':records}

def evaluate(out):
    cfg=yaml.safe_load((out/'config.yaml').read_text());torch.set_num_threads(8);runner=BehaviorTrainingRunner(cfg);trainer=Trainer(cfg,out,runner)
    summaries={p.parent.name:read(p) for p in out.glob('*/summary.json')};details={}
    for method in ['target_only','full','full_p3']:
        if method not in summaries:continue
        if (out/method/'post_training_diagnostics.json').exists():
            details[method]=read(out/method/'post_training_diagnostics.json');continue
        summary=summaries[method];selected=summary['diagnostic_or_selected'];sub=trainer.subset();sub.load_trainable_state(torch.load(out/method/f'step{selected["step"]}.pt',weights_only=True))
        folder=out/method;d={}
        for kind in ['json','strong']:
            base=observed(runner,trainer.splits['validation'],cfg,sub,kind);ablated=observed(runner,trainer.splits['validation'],cfg,sub,kind,True)
            dump(folder/f'natural_{kind}.json',base);dump(folder/f'ablation_{kind}.json',ablated)
            active=[i for i,r in enumerate(base) if r['ablation_positive_positions']>0];successful_active=[i for i in active if base[i]['format_valid']]
            d[kind]={'coverage':coverage(base),'overall':paired(base,ablated),'naturally_active':paired([base[i] for i in active],[ablated[i] for i in active]) if active else None,'naturally_active_and_json':paired([base[i] for i in successful_active],[ablated[i] for i in successful_active]) if successful_active else None}
        representation=representation_generalization(runner,sub,trainer.splits['validation'],cfg);dump(folder/'representation_generalization.json',representation)
        # Same prompt/token reference, fixed output slots: report proxy fidelity separately from free generation.
        runner.control=sub;refs=trainer.refs;slot_metrics=[]
        for b,ids in enumerate(refs['prefix_ids']):
            kls=[];massdrops=[];mismatches=[]
            for start in range(0,len(refs['rows']),8):
                rows=refs['rows'][start:start+8]
                with torch.no_grad():
                    from .behavior_losses import option_distribution
                    logits,_=runner.batch_forward([r['prompt'] for r in rows],[ids]*len(rows),control_config(selected['c']));q,m=option_distribution(logits[:,0],refs['option_ids'])
                    bq=torch.tensor([r['slot_logq'][b] for r in rows],device=runner.device);bm=torch.tensor([r['slot_logmass'][b] for r in rows],device=runner.device)
                    kls.extend((bq.exp()*(bq-q)).sum(-1).tolist());massdrops.extend((bm-m).relu().tolist())
            slot_metrics.append({'slot':refs['prefixes'][b],'train_mean_KL':float(np.mean(kls)),'train_mean_logmass_drop':float(np.mean(massdrops))})
        # Fixed-reference structure loss decomposition, before versus after training.
        decomposed={}
        for label,ctrl in [('initial',trainer.subset()),('trained',sub)]:
            runner.control=ctrl;all_losses=[];first_preds=[]
            for start in range(0,len(refs['rows']),8):
                batch=refs['rows'][start:start+8];ys=[r['target']['ids'] for r in batch]
                with torch.no_grad():
                    logits,_=runner.batch_forward([r['prompt'] for r in batch],ys,control_config(trainer.c),True)
                    labels=torch.tensor(ys,device=runner.device)
                    losses=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),labels.reshape(-1),reduction='none').reshape(labels.shape)
                    all_losses.extend(losses.cpu().tolist());first_preds.extend((logits[:,0].argmax(-1)==labels[:,0]).cpu().tolist())
            decomposed[label]={'mean_nll_by_token':np.mean(all_losses,axis=0).tolist(),'first_json_token_argmax_rate':float(np.mean(first_preds)),'token_labels':[runner.tokenizer.decode([token]) for token in refs['rows'][0]['target']['ids']]}
        # Reconstruction metric intervals resample independent question/text clusters.
        pool=trainer.evalpool;per=[]
        with torch.no_grad():
            for start in range(0,len(pool['h']),512):
                h=pool['h'][start:start+512].to(runner.device);z=runner.sae.encode(h);oldrec=runner.sae.decode(z);newrec=sub.reconstruct(h,pool['frozen_part'][start:start+512].to(runner.device))
                old_l0=(z>0).sum(-1);new_l0=old_l0-(z[:,sub.indices]>0).sum(-1)+(sub.encode_local(h)>0).sum(-1)
                per.extend(torch.stack([(newrec-h).square().sum(-1)-(oldrec-h).square().sum(-1),new_l0-old_l0,old_l0],dim=-1).cpu().tolist())
        manifests=read(out/'replay_manifest.json')['pools']['eval'];groups={}
        for values,manifest in zip(per,manifests):
            source=manifest['source'];cluster=source.rsplit(':',1)[0] if source.startswith('mmlu:') else source
            groups.setdefault(cluster,[]).append(values)
        sums=np.array([np.sum(v,axis=0) for v in groups.values()]);counts=np.array([len(v) for v in groups.values()]);rng=np.random.default_rng(cfg['seed']);draws=rng.integers(len(groups),size=(2000,len(groups)));total=sums[draws].sum(axis=1);cnt=counts[draws].sum(axis=1)
        fvu_delta=total[:,0]/cnt/trainer.evalvar;l0_relative=total[:,1]/total[:,2]
        fidelity_ci={'resampling_unit':'question or generic-text chunk','clusters':len(groups),'delta_FVU_ci95':np.quantile(fvu_delta,[.025,.975]).tolist(),'relative_L0_change_ci95':np.quantile(l0_relative,[.025,.975]).tolist()}
        # Perturbation scale on the selected free-generation trace.
        runner.control=sub;selected_rows=generate(runner,trainer.splits['validation'],cfg,control=control_config(selected['c']));dump(folder/'selected_validation_with_perturbation.json',selected_rows)
        prior=read(folder/f'validation_step{selected["step"]}_c{selected["c_multiplier"]:g}.json')
        raw_matches=sum(a['raw_generated_token_ids']==b['raw_generated_token_ids'] for a,b in zip(selected_rows,prior))
        metric_changes={key:sum(a[key]!=b[key] for a,b in zip(selected_rows,prior)) for key in ['format_valid','parsed_answer','correct','truncated']}
        # Preserve and disclose any raw-text drift; do not claim bitwise generation reproducibility.
        repeated=generate(runner,trainer.splits['validation'],cfg,control=control_config(selected['c']))
        repeat_matches=sum(a['raw_generated_token_ids']==b['raw_generated_token_ids'] for a,b in zip(selected_rows,repeated))
        d['generation_reload_check']={'previous_process_raw_matches':raw_matches,'n':len(prior),'metric_changed_sample_counts':metric_changes,'same_process_repeat_raw_matches':repeat_matches,'previous_process_metrics':paired(trainer.base,prior),'reloaded_metrics':paired(trainer.base,selected_rows)}
        dump(folder/'generation_reload_check.json',d['generation_reload_check'])
        rel=[e['relative_perturbation_per_row'][e['batch_row']] for r in selected_rows for e in r['intervention_events']]
        d['perturbation']={'relative_squared_norm_mean':float(np.mean(rel)),'relative_squared_norm_p95':float(np.quantile(rel,.95)),'relative_squared_norm_max':float(np.max(rel))}
        d['representation']=representation['metrics'];d['train_slot_proxies']=slot_metrics;d['teacher_loss_decomposition']=decomposed;d['fidelity_intervals']=fidelity_ci;details[method]=d;dump(folder/'post_training_diagnostics.json',d);log(f'{method} representation and natural ablation finished')
    # Retain all real cases; never synthesize or repair outputs.
    cases={};base=trainer.base
    for method,summary in summaries.items():
        e=summary['diagnostic_or_selected'];rows=read(out/method/f'validation_step{e["step"]}_c{e["c_multiplier"]:g}.json')
        success=[];changed=[];fail=[]
        for a,b in zip(base,rows):
            rec={'sample_id':a['sample_id'],'gold':a['gold_answer'],'baseline_answer':a['parsed_answer'],'controlled_answer':b['parsed_answer'],'baseline_raw':a['raw_generated_text'],'controlled_raw':b['raw_generated_text'],'baseline_stop':a['stop_reason'],'controlled_stop':b['stop_reason'],'correct':bool(b['correct'])}
            if b['format_valid'] and a['parsed_answer'] is not None and a['parsed_answer']==b['parsed_answer']:success.append(rec)
            if b['format_valid'] and a['parsed_answer'] is not None and a['parsed_answer']!=b['parsed_answer']:changed.append(rec)
            if not b['format_valid']:fail.append(rec)
        cases[method]={'format_success_preserved_answer':success,'format_success_changed_answer':changed,'format_failure':fail}
    dump(out/'real_cases.json',cases);dump(out/'post_training_summary.json',details)
    # Final snapshot of all completed arms, including the preregistered P=3 extension if run.
    dump(out/'pilot_summary.json',{'methods':list(summaries.values()),'baselines':read(out/'baseline_controls.json'),'frozen_exact':read(out/'frozen_hash_after.json')['exact_match'],'formal_test_accessed':False})
    log('Post-training diagnostics complete')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();evaluate(Path(a.out))
