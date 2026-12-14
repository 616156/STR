"""Versioned no-format SAE pilot: online line stop and natural-decision alignment."""
import argparse,json,time,math,hashlib
from pathlib import Path
import numpy as np
import torch
import yaml
from .behavior_training_model import BehaviorTrainingRunner
from .behavior_objective_v2 import separated_terms,weighted_objective,conditional_decision_loss
from .behavior_losses import preservation_loss
from .behavior_run_guards import check_protocol_gate,ensure_preparation_compatible
from .train_behavior_sae import Trainer,read,control_config,fidelity,reconstruction_nll,export_audit,feasible,real_audit
from .trainable_sae_subset import TrainableSAESubset,LearnableDirection
from .prepare_behavior_training import log
from .sae_metrics import score,paired,bootstrap
from .rank_sae_features import dump

class V2Trainer(Trainer):
    def __init__(self,cfg,out,runner):
        if cfg.get('protocol_version')!='answer_line_v2':raise ValueError('V2 trainer requires online line protocol')
        ensure_preparation_compatible(out,cfg)
        check_protocol_gate(cfg,read(out/'protocol.json')['discovery']['minimal'])
        super().__init__(cfg,out,runner)
        self.trainbase={r['sample_id']:r for r in read(out/'train_baseline.json')}
        self.v2=cfg['v2'];self.option_ids=self.refs['option_ids']
        self.original_nll=read(out/'original_reconstruction_nll_v2.json') if (out/'original_reconstruction_nll_v2.json').exists() else None
    def make_control(self,arm):
        return self.subset() if arm['kind']=='sae' else LearnableDirection(self.runner.sae,self.t['target'])
    def generate_rows(self,base,control,c):
        self.runner.control=control;rows=[];batch=self.cfg['generation']['batch_size']
        ic=None if control is None else control_config(c)
        for at in range(0,len(base),batch):
            part=base[at:at+batch]
            for b,r in zip(part,self.runner.generate_records([r['prompt'] for r in part],ic)):
                rows.append(dict(sample_id=b['sample_id'],prompt=b['prompt'],**r,**score(r['answer_text'],b['gold_answer'],r['truncated'])))
        return rows
    def teacher(self,control,c,rows):
        self.runner.control=control
        logits,delta=self.runner.batch_forward([r['prompt'] for r in rows],[r['target']['ids'] for r in rows],control_config(c),True)
        terms,stats=separated_terms(logits,[r['target']['ids'] for r in rows],[r['target']['structure_mask'] for r in rows],self.option_ids,[r['natural_logq'] for r in rows])
        return terms,stats,delta
    def update(self,control,arm,entries,rng,opt):
        w=arm['weights'];batch=self.t['behavior_batch'];micro=self.t['microbatch'];c=self.s*arm['c_multiplier']
        chosen=rng.choice(len(entries),batch,replace=len(entries)<batch);opt.zero_grad();stats={}
        for at in range(0,batch,micro):
            rows=[entries[i] for i in chosen[at:at+micro]];factor=len(rows)/batch
            terms,st,delta=self.teacher(control,c,rows)
            loss=weighted_objective(terms,w)+w['delta']*delta
            (loss*factor).backward()
            for k,v in dict(**terms,**st,perturb=delta).items():stats[k]=stats.get(k,0.)+float(v.detach())*factor
            del terms,st,delta,loss
            if w['natural']:
                self.runner.control=control
                logits,_=self.runner.batch_forward([r['prompt'] for r in rows],[r['natural_prefix_ids'] for r in rows],control_config(c))
                q=torch.tensor([r['natural_logq'] for r in rows],device=self.runner.device)
                m=torch.tensor([r['natural_logmass'] for r in rows],device=self.runner.device)
                lp=conditional_decision_loss(logits[:,0],q,self.option_ids)
                (w['natural']*factor*lp).backward();stats['natural']=stats.get('natural',0.)+float(lp.detach())*factor
                del logits,lp
            if w['old_preserve']:
                for slot,ids in enumerate(self.refs['prefix_ids']):
                    logits,_=self.runner.batch_forward([r['prompt'] for r in rows],[ids]*len(rows),control_config(c))
                    q=torch.tensor([r['slot_logq'][slot] for r in rows],device=self.runner.device)
                    m=torch.tensor([r['slot_logmass'][slot] for r in rows],device=self.runner.device)
                    lp=preservation_loss(logits[:,0],q,m,self.option_ids)
                    (w['old_preserve']*.5*factor*lp).backward();stats['old_preserve']=stats.get('old_preserve',0.)+float(lp.detach())*.5*factor
                    del logits,lp
        if isinstance(control,TrainableSAESubset) and (w['rec'] or w['sparse'] or w['repr']):
            from .behavior_losses import representation_loss
            idx=torch.randint(len(self.train['h']),(self.t['replay_batch'],),device=self.runner.device)
            h=self.train['h'][idx];rec=(control.reconstruct(h,self.train['frozen_part'][idx])-h).square().sum(-1).mean()/self.var
            sparse=control.l0_local(h).mean();rep=rec.new_zeros(())
            if w['repr']:
                ids=torch.randint(len(self.repr['train']),(batch,),device=self.runner.device);pre=control.pre(self.repr['train'][ids])[...,0]
                rep=representation_loss(pre[:,0],pre[:,1],control.threshold[0],self.cache['temperature'],self.cache['margin'])
            (w['rec']*rec+w['sparse']*sparse+w['repr']*rep).backward()
            stats.update(rec=float(rec.detach()),sparse=float(sparse.detach()),repr=float(rep.detach()))
        grads={k:float(p.grad.norm()) if p.grad is not None else 0. for k,p in control.named_parameters()}
        if not all(math.isfinite(v) for v in stats.values()) or not all(math.isfinite(v) for v in grads.values()):raise FloatingPointError(stats)
        norm=torch.nn.utils.clip_grad_norm_(control.parameters(),self.t['grad_clip']);opt.step();control.project()
        return dict(**stats,gradient_norms=grads,gradient_norm_before_clip=float(norm))
    def evaluate(self,control,arm,step,folder,base,entries,multipliers):
        outputs=[];fid=None;nll=None
        if isinstance(control,TrainableSAESubset) and len(base)>self.v2['tiny_n']:
            fid=fidelity(self.runner,control,self.evalpool,self.evalvar)
            if self.original_nll is None:
                self.original_nll=reconstruction_nll(self.runner,None,self.texts);dump(self.out/'original_reconstruction_nll_v2.json',self.original_nll)
            nll=reconstruction_nll(self.runner,control,self.texts,self.original_nll)
        for mult in multipliers:
            c=self.s*mult;rows=self.generate_rows(base,control,c);m=paired(base,rows)
            objects=0
            for r in rows:
                try:objects+=isinstance(json.loads(r['answer_text']),dict)
                except (ValueError,TypeError):pass
            rec=dict(method=arm['name'],step=step,c_multiplier=mult,c=c,**m,
                     json_object_syntax_rate=objects/len(rows),completion_rate=sum(r['completed_normally'] for r in rows)/len(rows),
                     behavior_feasible=feasible(m,self.cfg),fidelity=fid,reconstruction_nll=nll)
            rec['fidelity_pass']=fid is None or (fid['delta_FVU']<=self.t['fidelity_fvu_increase_max'] and abs(fid['relative_L0_change'])<=self.t['fidelity_l0_relative_max'] and nll['delta_nll']<=self.t['fidelity_nll_increase_max'])
            ev=[e for r in rows for e in r['intervention_events']]
            rec['actual_delta_norm_mean']=float(np.mean([e['delta_norm'] for e in ev]));rec['actual_delta_norm_max']=max(e['delta_norm'] for e in ev)
            stats={}
            with torch.no_grad():
                for at in range(0,len(entries),4):
                    part=entries[at:at+4];terms,aux,delta=self.teacher(control,c,part)
                    for k,v in dict(**terms,**aux,relative_perturbation=delta).items():stats[k]=stats.get(k,0.)+float(v)*len(part)/len(entries)
            rec['teacher_training_probe']=stats
            # Every supplied tiny reference retains its old a0; no denominator shrinkage.
            if len(base)==len(entries) and [b['sample_id'] for b in base]==[e['sample_id'] for e in entries]:rec['a0_match_rate']=sum(r['parsed_answer']==e['a0'] for r,e in zip(rows,entries))/len(rows)
            dump(folder/f'generation_step{step}_c{mult:g}.json',rows);outputs.append(rec)
            log(f'{arm["name"]} step{step} c={mult:g}s: J={m["J"]:.4f} A={m["A"]:.4f} F={m["F"]:.4f} feasible={rec["behavior_feasible"]}')
        self.runner.control=None;return outputs
    def train_arm(self,arm,tiny=False):
        folder=self.out/('tiny' if tiny else 'arms')/arm['name'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'summary.json').exists():return read(folder/'summary.json')
        torch.manual_seed(self.cfg['seed']);rng=np.random.default_rng(self.cfg['seed']);control=self.make_control(arm)
        entries=self.refs['rows']
        if tiny:
            entries=sum([sorted([r for r in entries if r['a0']==a],key=lambda r:(len(self.runner.tokenizer.encode(r['prompt'])),r['sample_id']))[:2] for a in 'ABCD'],[])
            if len(entries)!=self.v2['tiny_n']:raise ValueError('Insufficient a0 classes for fixed tiny test')
        base=[self.trainbase[r['sample_id']] for r in entries] if tiny else self.base
        probe=entries if tiny else entries[:32]
        steps=self.v2['tiny_steps'] if tiny else self.t['joint_steps']
        mults=[arm['c_multiplier']] if tiny else self.v2['evaluation_multipliers']
        dump(folder/'arm.json',dict(**arm,objective_version='natural_conditional_only_v2',tiny=tiny,training_sample_ids=[r['sample_id'] for r in entries]))
        torch.save(control.trainable_state(),folder/'step0.pt')
        opt=torch.optim.AdamW(control.parameters(),lr=arm['lr'],weight_decay=0)
        start=time.monotonic();history=[];evaluations=[];torch.cuda.reset_peak_memory_stats()
        for step in range(1,steps+1):
            stats=self.update(control,arm,entries,rng,opt);history.append(dict(step=step,**stats,elapsed_seconds=time.monotonic()-start))
            if step%50==0:
                log(f'{arm["name"]} {step}/{steps}: start={stats["start"]:.3f} answer={stats["answer"]:.3f} decision={stats["decision"]:.3f}')
                dump(folder/'loss_history.json',history)
            if step==steps or (not tiny and step%self.t['validate_every']==0):
                torch.save(control.trainable_state(),folder/f'step{step}.pt')
                evaluations+=self.evaluate(control,arm,step,folder,base,probe,mults);dump(folder/'evaluations.json',evaluations)
        if tiny:
            final=evaluations[-1];gate=self.v2['tiny_gate'];passed=final['J']>=gate['min_J'] and final['a0_match_rate']>=gate['min_a0_match']
            summary={'arm':arm,'tiny':True,'passed':passed,'final':final}
        else:
            train_base=[self.trainbase[r['sample_id']] for r in entries]
            train_raw=self.generate_rows(train_base,control,self.s*arm['c_multiplier'])
            train_metrics=paired(train_base,train_raw)
            train_metrics['a0_match_rate']=sum(r['parsed_answer']==e['a0'] for r,e in zip(train_raw,entries))/len(entries)
            dump(folder/'train_final_generation.json',train_raw);dump(folder/'train_final_metrics.json',train_metrics)
            possible=[e for e in evaluations if e['behavior_feasible'] and e['fidelity_pass']]
            key=lambda e:(e['c'],-e['J'],e['F'],e['step'])
            selected=min(possible,key=key) if possible else None
            diagnostic=max(evaluations,key=lambda e:(e['J'],-e['F'],e['A'],-e['c'],-e['step']))
            point=selected or diagnostic
            control.load_trainable_state(torch.load(folder/f'step{point["step"]}.pt',map_location=self.runner.device,weights_only=True))
            saved=read(folder/f'generation_step{point["step"]}_c{point["c_multiplier"]:g}.json')
            point=dict(point,ci95=bootstrap(base,saved,repeats=self.cfg['statistics']['bootstrap_samples'],seed=self.cfg['seed']))
            export=export_audit(control,folder/'diagnostic_or_selected_full_sae.npz') if isinstance(control,TrainableSAESubset) else None
            repeat=self.generate_rows(base[:8],control,point['c'])
            raw_match=sum(r['raw_generated_token_ids']==s['raw_generated_token_ids'] for r,s in zip(repeat,saved[:8]))
            dump(folder/'repeat_first8.json',repeat)
            # u=0 is checked on real logits independently of answer extraction.
            y=[entries[0]['target']['ids']];p=[entries[0]['prompt']];self.runner.control=control
            with torch.no_grad():
                a,_=self.runner.batch_forward(p,y,targets=True)
                b,_=self.runner.batch_forward(p,y,dict(control_config(point['c']),u=0),targets=True)
            assert torch.equal(a,b),'Control-off changes logits'
            summary={'arm':arm,'tiny':False,'feasible_selection':selected,'diagnostic_or_selected':point,
                     'selection_status':'FEASIBLE_EXPLORATORY_VALIDATION' if selected else 'NO_FEASIBLE_CHECKPOINT',
                     'repeat_raw_matches_first8':raw_match,'control_off_exact_logits':True,'export_audit':export,
                     'validation_configurations':len(evaluations),'train_final_metrics':train_metrics,'formal_test_accessed':False}
        summary.update(objective_version='natural_conditional_only_v2',behavior_steps=steps,behavior_n=len(entries),elapsed_seconds=time.monotonic()-start,
                       peak_gpu_GB=torch.cuda.max_memory_allocated()/1e9,trainable_parameters=sum(p.numel() for p in control.parameters()))
        dump(folder/'summary.json',summary);self.runner.control=None;return summary
    def reference_audit(self):
        sub=self.subset()
        audit=real_audit(self.runner,sub,self.refs,self.c,check_shift=False)
        audit['answer_token_excluded_from_structure_mask']=audit.pop('answer_token_excluded')
        audit['answer_token_supervised_by_v2_objective']=True
        audit['threshold_surrogate_analytic_tests']='tests_final.log'
        # Varying sequence lengths change bfloat16 GEMM rounding. Audit causal
        # alignment in float32, then restore each original parameter dtype exactly.
        row=self.refs['rows'][0];y=row['target']['ids'];dtypes=[p.dtype for p in self.runner.model.parameters()]
        try:
            for param in self.runner.model.parameters():param.data=param.data.float()
            with torch.no_grad():
                short,_=self.runner.batch_forward([row['prompt']],[y],targets=True)
                ids=self.runner.tokenizer.encode(row['prompt'],add_special_tokens=True)+y
                full=self.runner.model(input_ids=torch.tensor([ids],device=self.runner.device),use_cache=False,logits_to_keep=len(y)+1).logits[:,:-1]
            audit['causal_shift_float32_max_abs_error']=float((short-full).abs().max())
            torch.testing.assert_close(short,full,atol=2e-4,rtol=2e-5)
            audit['causal_shift_checked']=True
            audit['causal_shift_precision']='float32; original parameter dtypes restored afterwards'
        finally:
            for param,dtype in zip(self.runner.model.parameters(),dtypes):param.data=param.data.to(dtype)
        dump(self.out/'real_model_audit_v2.json',audit)
        self.original_nll=reconstruction_nll(self.runner,None,self.texts)
        dump(self.out/'original_reconstruction_nll_v2.json',self.original_nll)
        dump(self.out/'original_fidelity_v2.json',fidelity(self.runner,None,self.evalpool,self.evalvar))
        log('V2 real-model gradient, zero-control, causal-shift and fidelity reference audit complete')
    def run_baselines(self):
        from .prepare_behavior_training import generate
        rows=[];self.runner.control=None
        strong=generate(self.runner,self.splits['validation'],self.cfg,'strong')
        dump(self.out/'validation_strong_v2.json',strong)
        rows.append({'method':'strong_3shot',**paired(self.base,strong)})
        control=self.subset()
        for mult in self.v2['evaluation_multipliers']:
            raw=self.generate_rows(self.base,control,self.s*mult)
            dump(self.out/f'validation_original_c{mult:g}.json',raw)
            rows.append({'method':'original_sae_clamp','c_multiplier':mult,**paired(self.base,raw)})
        self.runner.control=None
        dump(self.out/'baseline_controls_v2.json',rows)
        log('V2 strong-prompt and original-SAE controls complete')
    def run_tiny(self):
        results=[self.train_arm(a,True) for a in self.v2['tiny_arms']]
        gate={'passed':any(r['passed'] for r in results),'results':results,'no_validation_used_for_gate':True}
        dump(self.out/'tiny_gate.json',gate)
        if not gate['passed']:raise RuntimeError('Tiny format/retention gate failed; broad training is not authorized by this protocol')
    def run_arms(self,names):
        if not read(self.out/'tiny_gate.json')['passed']:raise ValueError('Tiny gate failed')
        known={a['name']:a for a in self.v2['arms']}
        if set(names)-set(known):raise ValueError('Unknown v2 arm')
        for name in names:self.train_arm(known[name])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--tiny',action='store_true');p.add_argument('--baselines',action='store_true');p.add_argument('--reference-audit',action='store_true');p.add_argument('--arms',nargs='+');args=p.parse_args()
    out=Path(args.out);cfg=yaml.safe_load((out/'config.yaml').read_text());torch.set_num_threads(8);torch.manual_seed(cfg['seed'])
    runner=BehaviorTrainingRunner(cfg);trainer=V2Trainer(cfg,out,runner)
    name='tiny' if args.tiny else 'baselines' if args.baselines else 'reference_audit' if args.reference_audit else '_'.join(args.arms or [])
    if not name:raise ValueError('Specify --tiny, --baselines, or --arms')
    audit=out/'execution_audits';audit.mkdir(exist_ok=True)
    source={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('experiment/src').glob('*.py')}
    snapshot=audit/(name+'_sources');snapshot.mkdir(exist_ok=True)
    for file in Path('experiment/src').glob('*.py'):(snapshot/file.name).write_bytes(file.read_bytes())
    before=runner.weight_fingerprint();dump(audit/f'{name}_before.json',{'sha256':before,'sources':source})
    if args.tiny:trainer.run_tiny()
    elif args.baselines:trainer.run_baselines()
    elif args.reference_audit:trainer.reference_audit()
    else:trainer.run_arms(args.arms)
    after=runner.weight_fingerprint();assert before==after,'Frozen parameters changed'
    dump(audit/f'{name}_after.json',{'sha256':after,'exact_match':True})
    log('V2 requested work completed; frozen hashes match')
