"""Bounded, auditable SAE training pilot and matched learnable-direction control."""
import argparse,json,time,math,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from .behavior_training_model import BehaviorTrainingRunner
from .behavior_training_data import load_training_splits,task_prompt
from .behavior_losses import representation_loss,preservation_loss,option_distribution
from .trainable_sae_subset import TrainableSAESubset,LearnableDirection,tensor_hash
from .prepare_behavior_training import generate,log
from .sae_metrics import paired,bootstrap
from .rank_sae_features import dump
from .behavior_run_guards import check_protocol_gate

def read(path):return json.loads(path.read_text())

def control_config(c,method='full'):
    return {'mode':'direction' if method=='direction' else 'clamp','feature':10760,'c':float(c),'u':1.}

@torch.no_grad()
def fidelity(runner,control,pool,var):
    error=0.;l0=0.;local_active=None;initial_l0=0.;original_error=0.
    for start in range(0,len(pool['h']),512):
        h=pool['h'][start:start+512].to(runner.device);frozen=pool['frozen_part'][start:start+512].to(runner.device)
        z=runner.sae.encode(h);recon=runner.sae.decode(z)
        original_error+=float((recon-h).square().sum());initial_l0+=float((z>0).sum())
        if control is None or isinstance(control,LearnableDirection):new=recon;newz=z
        else:
            new=control.reconstruct(h,frozen);newz=z.clone();newz[:,control.indices]=control.encode_local(h)
        error+=float((new-h).square().sum());l0+=float((newz>0).sum())
        active=(newz>0).any(0);local_active=active if local_active is None else local_active|active
    n=len(pool['h']);fvu=error/n/var;origfvu=original_error/n/var
    return {'FVU':fvu,'original_FVU':origfvu,'delta_FVU':fvu-origfvu,'mean_L0':l0/n,'original_mean_L0':initial_l0/n,'relative_L0_change':l0/initial_l0-1,'dead_fraction':float((~local_active).float().mean()),'original_dead_fraction':pool['original_dead_fraction'],'positions':n}

@torch.no_grad()
def reconstruction_nll(runner,control,texts,original=None):
    previous=runner.control;runner.control=control;losses=[]
    for row in texts:
        ids=runner.tokenizer.encode(row['text'],add_special_tokens=True)[:128]
        x=torch.tensor([ids],device=runner.device)
        with runner.intervene({'mode':'reconstruct'}):logits=runner.model(input_ids=x,use_cache=False).logits
        nll=F.cross_entropy(logits[0,:-1].float(),x[0,1:],reduction='mean');losses.append(float(nll))
    runner.control=previous
    out={'mean_nll':float(np.mean(losses)),'per_document_nll':losses,'documents':len(losses),'tokens_per_document_max':128}
    if original is not None:
        delta=np.array(losses)-np.array(original['per_document_nll']);rng=np.random.default_rng(20260908)
        boot=np.mean(rng.choice(delta,(2000,len(delta)),replace=True),axis=1)
        out.update(delta_nll=float(delta.mean()),delta_nll_ci95=[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))])
    return out

@torch.no_grad()
def repr_metrics(control,pairs,temperature):
    h=pairs.to(control.encoder.device);pre=control.pre(h)[...,0];z=control.target_z(h);pos=pre[:,0];neg=pre[:,1]
    auc=((pos[:,None]>neg[None,:]).float()+.5*(pos[:,None]==neg[None,:]).float()).mean()
    return {'pairs':len(pairs),'AUROC_pre':float(auc),'positive_coverage':float((z[:,0]>0).float().mean()),'negative_coverage':float((z[:,1]>0).float().mean()),'positive_mean_z':float(z[:,0].mean()),'negative_mean_z':float(z[:,1].mean()),'threshold':float(control.threshold[0]),'pre_positive_mean':float(pos.mean()),'pre_negative_mean':float(neg.mean())}

def feasible(m,cfg):
    c=cfg['criteria'];return m['delta_J']>=c['min_json_gain'] and m['delta_A']>=-c['max_accuracy_drop'] and m['F'] is not None and m['F']<=c['max_flip_rate'] and m['degradation_rate']<=c['max_degradation_rate']

def export_audit(control,path):
    control.export(path);indices=control.indices.cpu().numpy();frozen=np.setdiff1d(np.arange(control.base.width),indices)
    with np.load(path) as a:
        for k in ['W_dec','b_enc','threshold']:assert np.array_equal(a[k][frozen],getattr(control.base,k).cpu().numpy()[frozen]),k
        assert np.array_equal(a['W_enc'][:,frozen],control.base.W_enc.cpu().numpy()[:,frozen])
        assert np.array_equal(a['b_dec'],control.base.b_dec.cpu().numpy())
        # Full exported representation equals the trainable module, including the trained encoder.
        h=torch.randn(4,control.base.d_model,device=control.encoder.device)
        w=torch.from_numpy(a['W_enc']).to(h.device);b=torch.from_numpy(a['b_enc']).to(h.device);theta=torch.from_numpy(a['threshold']).to(h.device)
        z=(h@w+b).relu()*((h@w+b)>theta)
        recon=z@torch.from_numpy(a['W_dec']).to(h.device)+torch.from_numpy(a['b_dec']).to(h.device)
        torch.testing.assert_close(recon,control.reconstruct(h),atol=3e-4,rtol=3e-5)
    return {'frozen_slices_exact':True,'full_checkpoint_reload_matches':True,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

def real_audit(runner,sub,refs,c,check_shift=True):
    runner.control=sub;row=refs['rows'][0];prompts=[row['prompt']];y=[row['target']['ids']]
    with torch.no_grad():
        base,_=runner.batch_forward(prompts,y,targets=True)
        zero,_=runner.batch_forward(prompts,y,dict(control_config(c),u=0),targets=True)
    assert torch.equal(base,zero),'zero-control logits differ'
    origstate=sub.trainable_state();sub.zero_grad()
    # Check the real LM behavior path with an active target; temporarily raise its encoder bias.
    with torch.no_grad():sub.encoder_bias[0].add_(max(0.,float(sub.threshold[0]-sub.pre(torch.zeros(1,sub.base.d_model,device=runner.device))[0,0]))+10.)
    logits,_=runner.batch_forward(prompts,y,control_config(c),targets=True)
    loss=F.cross_entropy(logits[0].float(),torch.tensor(y[0],device=runner.device),reduction='none')
    mask=torch.tensor(row['target']['structure_mask'],device=runner.device);loss[mask].mean().backward()
    grads={k:float(p.grad.norm()) if p.grad is not None else 0. for k,p in sub.named_parameters()}
    assert grads['encoder']>0 and grads['decoder']>0,'LM gradient severed'
    assert all(p.grad is None and not p.requires_grad for p in runner.model.parameters())
    sub.load_trainable_state(origstate);sub.zero_grad();runner.control=None
    assert len(y[0])==len(mask) and not mask[3]
    # Causal shift must match direct full-forward next-token scores.
    ids=runner.tokenizer.encode(row['prompt'],add_special_tokens=True)+y[0]
    with torch.no_grad():direct=runner.model(input_ids=torch.tensor([ids],device=runner.device),use_cache=False,logits_to_keep=len(y[0])+1).logits[:,:-1]
    shift_error=float((base.float()-direct.float()).abs().max())
    if check_shift:torch.testing.assert_close(base,direct,atol=.04,rtol=.01)
    return {'causal_shift_bfloat16_max_abs_error':shift_error,'zero_control_exact_logits':True,'real_lm_behavior_gradient_norms_active_test':grads,'frozen_lm_no_gradients':True,'causal_shift_checked':check_shift,'answer_token_excluded':True,'threshold_surrogate_analytic_tests':'unit_tests.log'}

class Trainer:
    def __init__(self,cfg,out,runner):
        self.cfg=cfg;self.t=cfg['training'];self.out=out;self.runner=runner
        self.splits=load_training_splits(cfg,out);self.refs=read(out/'behavior_references.json');self.base=read(out/'validation_baseline.json')
        self.cache=torch.load(out/'activation_cache.pt',map_location='cpu',weights_only=False)
        self.train={k:v.to(runner.device) if torch.is_tensor(v) else v for k,v in self.cache['replay']['train'].items()}
        self.evalpool=self.cache['replay']['eval'];self.repr={k:v.to(runner.device) for k,v in self.cache['representation'].items()}
        self.var=float(self.train['h'].var(dim=0,unbiased=False).sum());self.evalvar=float(self.evalpool['h'].var(dim=0,unbiased=False).sum())
        self.s=read(out/'protocol.json')['scales']['10760']['s'];self.c=self.s*self.t['initial_c_multiplier']
        self.texts=read(out/'replay_manifest.json')['eval_texts_for_nll'];self.original_nll=None
    def subset(self):return TrainableSAESubset(self.runner.sae,self.t['target'],self.t['local_features'],self.t['ste_bandwidth'])
    def replay_loss(self,sub,idx,lam_s,with_repr=True):
        h=self.train['h'][idx];recon=sub.reconstruct(h,self.train['frozen_part'][idx]);rec=(recon-h).square().sum(-1).mean()/self.var
        sparse=sub.l0_local(h).mean();r=rec.new_zeros(())
        if with_repr:
            pairidx=torch.randint(len(self.repr['train']),(self.t['behavior_batch'],),device=self.runner.device)
            pre=sub.pre(self.repr['train'][pairidx])[...,0]
            r=representation_loss(pre[:,0],pre[:,1],sub.threshold[0],self.cache['temperature'],self.cache['margin'])
        loss=self.t.get('lambda_rec',1.)*rec+lam_s*sparse+self.t['lambda_repr']*r
        return loss,{'rec':float(rec.detach()),'sparse_local_L0':float(sparse.detach()),'repr':float(r.detach())}
    def calibrate(self):
        path=self.out/'sparse_calibration.json'
        if path.exists():return read(path)['selected_lambda']
        original=self.subset();state=original.trainable_state();values=[]
        h=self.train['h'][:4096]
        with torch.no_grad():baseline=float((original.encode_local(h)>0).sum(-1).float().mean())
        for lam in self.t['sparse_calibration_grid']:
            torch.manual_seed(self.cfg['seed']);sub=self.subset();sub.load_trainable_state(state);opt=torch.optim.AdamW(sub.parameters(),lr=self.t['learning_rate'],weight_decay=0)
            for _ in range(self.t['sparse_calibration_steps']):
                idx=torch.randint(len(self.train['h']),(self.t['replay_batch'],),device=self.runner.device);opt.zero_grad();loss,_=self.replay_loss(sub,idx,lam,False);loss.backward();torch.nn.utils.clip_grad_norm_(sub.parameters(),1.);opt.step();sub.project()
            with torch.no_grad():l0=float((sub.encode_local(h)>0).sum(-1).float().mean())
            values.append({'lambda':lam,'local_L0':l0,'original_local_L0':baseline,'absolute_change':abs(l0-baseline)})
        selected=min(values,key=lambda x:(x['absolute_change'],x['lambda']))['lambda'];dump(path,{'train_only':True,'grid':values,'selected_lambda':selected,'steps_per_candidate':self.t['sparse_calibration_steps']});return selected
    def evaluate(self,control,method,step,folder):
        self.runner.control=control;rows=[]
        for mult in self.t['c_multipliers']:
            generated=generate(self.runner,self.splits['validation'],self.cfg,control=control_config(self.s*mult,method))
            m=paired(self.base,generated);entry={'method':method,'step':step,'c_multiplier':mult,'c':self.s*mult,**m,'behavior_feasible':feasible(m,self.cfg)}
            dump(folder/f'validation_step{step}_c{mult:g}.json',generated);rows.append(entry)
        self.runner.control=None
        if isinstance(control,TrainableSAESubset):
            fid=fidelity(self.runner,control,self.evalpool,self.evalvar)
            rep={k:repr_metrics(control,p,self.cache['temperature']) for k,p in self.repr.items()}
            dump(folder/f'fidelity_step{step}.json',dict(**fid,representation=rep))
        else:fid=None
        for e in rows:
            e['fidelity']=fid;e['fidelity_basic_pass']=fid is None or(fid['delta_FVU']<=self.t['fidelity_fvu_increase_max'] and abs(fid['relative_L0_change'])<=self.t['fidelity_l0_relative_max'])
        log(f'{method} step {step}: '+', '.join(f'c={e["c_multiplier"]:g}s J={e["J"]:.3f} A={e["A"]:.3f} F={e["F"]:.3f}' for e in rows))
        return rows
    def train_method(self,method,lam_s):
        folder=self.out/method;folder.mkdir(exist_ok=True)
        if (folder/'summary.json').exists():log(f'{method} already completed');return read(folder/'summary.json')
        torch.manual_seed(self.cfg['seed']);rng=np.random.default_rng(self.cfg['seed']);control=LearnableDirection(self.runner.sae) if method=='direction' else self.subset()
        self.runner.control=control;opt=torch.optim.AdamW(control.parameters(),lr=self.t['learning_rate'],weight_decay=0)
        lam_p=0. if method=='target_only' else self.t.get('lambda_preserve_extension',3.) if method=='full_p3' else float(self.t['lambda_preserve'][-1])
        history=[];evaluations=[];start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        if isinstance(control,TrainableSAESubset):
            for step in range(1,self.t['warmup_steps']+1):
                idx=torch.randint(len(self.train['h']),(self.t['replay_batch'],),device=self.runner.device);opt.zero_grad();loss,parts=self.replay_loss(control,idx,lam_s);loss.backward();grad=torch.nn.utils.clip_grad_norm_(control.parameters(),1.);opt.step();control.project()
                history.append({'phase':'warmup','step':step,**parts,'total':float(loss.detach()),'grad_norm':float(grad)})
            rep=repr_metrics(control,self.repr['train'],self.cache['temperature']);dump(folder/'warmup_representation.json',rep)
            log(f'{method} warmup: positive coverage {rep["positive_coverage"]:.3f}, negative {rep["negative_coverage"]:.3f}')
            if rep['positive_coverage']==0:raise RuntimeError('Warmup target remains dead: diagnose before expensive rollouts')
        torch.save(control.trainable_state(),folder/'step0.pt');behavior_start=time.monotonic();benchmark_start=behavior_start
        entries=self.refs['rows'];batch=self.t['behavior_batch'];micro=self.t['microbatch'];prefix_ids=self.refs['prefix_ids'];option_ids=self.refs['option_ids']
        for step in range(1,self.t['joint_steps']+1):
            self.runner.control=control;chosen=rng.choice(len(entries),batch,replace=len(entries)<batch);opt.zero_grad();parts={'target':0.,'preserve':0.,'perturb':0.}
            for offset in range(0,batch,micro):
                samples=[entries[i] for i in chosen[offset:offset+micro]];p=[r['prompt'] for r in samples];ys=[r['target']['ids'] for r in samples]
                logits,delta=self.runner.batch_forward(p,ys,control_config(self.c,method),True)
                targets=torch.tensor(ys,device=self.runner.device);mask=torch.tensor([r['target']['structure_mask'] for r in samples],device=self.runner.device)
                ce=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.reshape(-1),reduction='none').reshape(targets.shape)
                target=ce[mask].mean();loss=self.t.get('lambda_target',1.)*target+self.t['lambda_delta']*delta
                parts['target']+=float(target.detach())*len(samples)/batch;parts['perturb']+=float(delta.detach())*len(samples)/batch
                # Backpropagate target separately to bound memory; gradients accumulate before one optimizer update.
                (loss*len(samples)/batch).backward()
                del logits,ce,loss,target,delta
                if lam_p:
                    for slot,ids in enumerate(prefix_ids):
                        logits,delta=self.runner.batch_forward(p,[ids]*len(samples),control_config(self.c,method))
                        q=torch.tensor([r['slot_logq'][slot] for r in samples],device=self.runner.device);m=torch.tensor([r['slot_logmass'][slot] for r in samples],device=self.runner.device)
                        keep=preservation_loss(logits[:,0],q,m,option_ids)
                        (lam_p*.5*keep*len(samples)/batch).backward();parts['preserve']+=float(keep.detach())*.5*len(samples)/batch
                        del logits,delta,keep
            if isinstance(control,TrainableSAESubset):
                idx=torch.randint(len(self.train['h']),(self.t['replay_batch'],),device=self.runner.device);replay,extra=self.replay_loss(control,idx,lam_s);replay.backward();parts.update(extra)
            grads={k:float(p.grad.norm()) if p.grad is not None else 0. for k,p in control.named_parameters()}
            if not all(math.isfinite(x) for x in grads.values()):raise FloatingPointError(f'Nonfinite gradient {grads}')
            grad=torch.nn.utils.clip_grad_norm_(control.parameters(),self.t['grad_clip']);opt.step();control.project()
            history.append({'phase':'joint','step':step,**parts,'gradient_norms':grads,'gradient_norm_before_clip':float(grad),'elapsed_seconds':time.monotonic()-start})
            if step==10:
                seconds=(time.monotonic()-benchmark_start)/10;bench={'seconds_per_joint_step_first10':seconds,'estimated_500_step_seconds':seconds*500,'peak_gpu_GB':torch.cuda.max_memory_allocated()/1e9,'trainable_parameters':sum(p.numel() for p in control.parameters())};dump(folder/'benchmark.json',bench);log(f'{method} first10 benchmark {bench}')
            if step%25==0:log(f'{method} step {step}/{self.t["joint_steps"]}: target={parts["target"]:.4f} preserve={parts["preserve"]:.4f}')
            if step%self.t['validate_every']==0:
                torch.save(control.trainable_state(),folder/f'step{step}.pt');evaluations+=self.evaluate(control,method,step,folder);dump(folder/'evaluations.json',evaluations);dump(folder/'loss_history.json',history)
        if isinstance(control,TrainableSAESubset):finalexport=export_audit(control,folder/'final_full_sae.npz')
        else:finalexport=None
        candidates=[e for e in evaluations if e['behavior_feasible'] and e['fidelity_basic_pass']]
        # No feasible checkpoint is still recorded as a failure. Diagnostic best is explicitly separate.
        selected=max(candidates,key=lambda e:(e['J'],-e['F'],e['A'],-e['step'],-e['c'])) if candidates else None
        diagnostic=max(evaluations,key=lambda e:(e['J'],-e['F'],e['A'],-e['step'],-e['c']))
        selected_entry=selected or diagnostic;control.load_trainable_state(torch.load(folder/f'step{selected_entry["step"]}.pt',weights_only=True))
        nll=None;checkpoint_audit=None
        if isinstance(control,TrainableSAESubset):
            nll=reconstruction_nll(self.runner,control,self.texts,self.original_nll);checkpoint_audit=export_audit(control,folder/'selected_full_sae.npz')
        selected_rows=read(folder/f'validation_step{selected_entry["step"]}_c{selected_entry["c_multiplier"]:g}.json')
        ci=bootstrap(self.base,selected_rows,repeats=self.cfg['statistics']['bootstrap_samples'],seed=self.cfg['seed'])
        selected_entry=dict(selected_entry,ci95=ci)
        summary={'method':method,'lambda_preserve':lam_p,'lambda_sparse':lam_s,'behavior_steps':self.t['joint_steps'],'warmup_steps':self.t['warmup_steps'] if method!='direction' else 0,'feasible_selection':selected,'diagnostic_or_selected':selected_entry,'selection_status':'feasible_validation' if selected else 'NO_FEASIBLE_CHECKPOINT_DIAGNOSTIC_ONLY','reconstruction_nll':nll,'full_fidelity_pass':(nll is None or nll['delta_nll']<=self.t['fidelity_nll_increase_max']) and selected_entry['fidelity_basic_pass'],'elapsed_seconds':time.monotonic()-start,'peak_gpu_GB':torch.cuda.max_memory_allocated()/1e9,'final_export_audit':finalexport,'selected_export_audit':checkpoint_audit,'validation_search_configurations':len(evaluations),'trainable_parameters':sum(p.numel() for p in control.parameters())}
        dump(folder/'summary.json',summary);self.runner.control=None;return summary
    def baselines(self):
        path=self.out/'baseline_controls.json'
        if path.exists():return read(path)
        rows=[];self.runner.control=None
        strong=generate(self.runner,self.splits['validation'],self.cfg,'strong');dump(self.out/'validation_strong.json',strong);rows.append({'method':'strong_3shot',**paired(self.base,strong)})
        scales=read(self.out/'protocol.json')['scales']
        for feat in [10760,10678]:
            for mode in ['clamp','add']:
                for mult in self.t['c_multipliers']:
                    s=scales[str(feat)]['s'];config={'feature':feat,'mode':mode,'c':s*mult,'scale':s,'alpha':mult,'position':'prompt_and_generation'}
                    generated=generate(self.runner,self.splits['validation'],self.cfg,control=config);m=paired(self.base,generated)
                    dump(self.out/f'validation_original_{feat}_{mode}_{mult:g}.json',generated);rows.append({'method':f'original_{feat}_{mode}','c_multiplier':mult,'c':s*mult,**m,'behavior_feasible':feasible(m,self.cfg)})
        dump(path,rows);log('Matched original SAE clamp/add and strong-prompt baselines complete');return rows
    def run(self,methods=None):
        if self.cfg.get('protocol_version')=='answer_line_v2':raise ValueError('Use experiment.src.train_behavior_v2 for the separated V2 objective')
        check_protocol_gate(self.cfg,read(self.out/'protocol.json')['discovery']['minimal'])
        requested=methods or self.t['methods']
        unknown=set(requested)-{'target_only','full','full_p3','direction'}
        if unknown:raise ValueError(f'Unsupported training methods (not silently mapped to full): {unknown}')
        hashpath=self.out/'frozen_hash_before.json'
        before=read(hashpath)['sha256'] if hashpath.exists() else self.runner.weight_fingerprint();dump(hashpath,{'sha256':before})
        sub=self.subset();audit=real_audit(self.runner,sub,self.refs,self.c);dump(self.out/'real_model_audit.json',audit)
        if not (self.out/'initial_full_sae.npz').exists():dump(self.out/'initial_export_audit.json',export_audit(sub,self.out/'initial_full_sae.npz'))
        dump(self.out/'initial_representation.json',{k:repr_metrics(sub,v,self.cache['temperature']) for k,v in self.repr.items()})
        initial=fidelity(self.runner,None,self.evalpool,self.evalvar)
        nllpath=self.out/'original_reconstruction_nll.json'
        self.original_nll=read(nllpath) if nllpath.exists() else reconstruction_nll(self.runner,None,self.texts);dump(nllpath,self.original_nll);dump(self.out/'original_fidelity.json',initial)
        baselines=self.baselines();lam_s=self.calibrate();log(f'Frozen sparse coefficient {lam_s}')
        summaries=[]
        for method in methods or self.t['methods']:summaries.append(self.train_method(method,lam_s))
        after=self.runner.weight_fingerprint();assert before==after,'Frozen model or original SAE changed';dump(self.out/'frozen_hash_after.json',{'sha256':after,'exact_match':True})
        dump(self.out/'pilot_summary.json',{'methods':summaries,'baselines':baselines,'frozen_exact':True,'formal_test_accessed':False})
        log('Pilot requested methods complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--methods',nargs='+');args=p.parse_args();out=Path(args.out);cfg=yaml.safe_load((out/'config.yaml').read_text());torch.set_num_threads(8);torch.manual_seed(cfg['seed'])
    Trainer(cfg,out,BehaviorTrainingRunner(cfg)).run(args.methods)
