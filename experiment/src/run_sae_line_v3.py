"""V3 fixed-data warm-start diagnostics; immutable V2 sources and restartable jobs."""
import argparse,copy,hashlib,json,math,random,time,shutil,platform
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from .behavior_training_model import BehaviorTrainingRunner
from .behavior_objective_v2 import separated_terms,weighted_objective
from .trainable_sae_subset import TrainableSAESubset,LearnableDirection,tensor_hash
from .train_behavior_sae import Trainer,read,control_config,fidelity,reconstruction_nll,export_audit
from .prepare_behavior_training import capture_ids,log
from .sae_adapter import GemmaScopeSAE,file_sha256
from .sae_metrics import score
from .sae_line_v3_metrics import distribution,evaluate_rows,perturbation,plateau

def dump(path,obj):
    path=Path(path);temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

def save(path,obj):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');torch.save(obj,tmp);tmp.replace(path)

def signature(paths):return {str(p):file_sha256(p) for p in paths}

class Experiment:
    def __init__(self,cfg,out):
        self.cfg=cfg;self.out=out;self.source=Path(cfg['source_run']);self.oldcfg=yaml.safe_load((self.source/'config.yaml').read_text())
        self.oldarm=read(self.source/'arms'/cfg['source_arm']/'arm.json')
        self.weights=self.oldarm['weights']
        assert self.weights['start']==self.weights['wrap']==self.weights['answer']==1
        assert not any(v for k,v in self.weights.items() if k not in {'start','wrap','answer'}),'Unexpected nonzero source loss: do not silently remove it'
        assert self.oldcfg['generation']['batch_size']==cfg['batch']==8 and self.oldcfg['training']['microbatch']==cfg['microbatch']==4
        assert self.oldcfg['protocol_version']=='answer_line_v2'
        torch.set_num_threads(8);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
        self.runner=BehaviorTrainingRunner(self.oldcfg);self.parent=Trainer(self.oldcfg,self.source,self.runner)
        self.refs=self.parent.refs['rows'];self.option_ids=self.parent.refs['option_ids'];self.c=cfg['c']
        self.base={k:read(self.source/f'{k}_baseline.json') for k in ['train','validation']}
        assert len(self.refs)==128 and len(self.base['validation'])==64
        assert [r['sample_id'] for r in self.refs]==[r['sample_id'] for r in self.base['train']]
        assert all(r['a0']==b['parsed_answer'] for r,b in zip(self.refs,self.base['train']))
        self.indices=read(self.source/'subset.json')['indices'];self.original_nll=read(self.source/'original_reconstruction_nll_v2.json')
        rng=np.random.default_rng(cfg['sampling_seed']);self.schedule=np.asarray([rng.choice(128,8,replace=False) for _ in range(cfg['max_cumulative_steps'])])
        self.probe_ids=np.random.default_rng(cfg['seed']).choice(128,cfg['gradient_probe_n'],replace=False).tolist()
        self.beta=read(out/'calibration.json')['beta'] if (out/'calibration.json').exists() else None
    def subset(self,warm=True):
        t=self.oldcfg['training'];sub=TrainableSAESubset(self.runner.sae,t['target'],t['local_features'],t['ste_bandwidth'],indices=self.indices)
        if warm:sub.load_trainable_state(torch.load(self.source/'arms'/self.cfg['source_arm']/'step500.pt',map_location=self.runner.device,weights_only=True))
        return sub
    def assert_inputs(self):
        expected=read(self.out/'input_manifest.json')['hashes'];now=signature([Path(p) for p in expected])
        if now!=expected:raise ValueError('Immutable V2 input fingerprint changed')
        if yaml.safe_load((self.out/'config.yaml').read_text())!=self.cfg:raise ValueError('V3 config changed after registration')
    def generate(self,control,rows,c=None,full=False):
        self.runner.control=control;ic=control_config(self.c if c is None else c) if control is not None or full else None;result=[]
        for i in range(0,len(rows),8):
            part=rows[i:i+8]
            for b,r in zip(part,self.runner.generate_records([x['prompt'] for x in part],ic)):
                result.append(dict(sample_id=b['sample_id'],prompt=b['prompt'],**r,**score(r['answer_text'],b['gold_answer'],r['truncated'])))
        return result
    def teacher_logits(self,control,rows,c):
        self.runner.control=control
        logits,_=self.runner.batch_forward([r['prompt'] for r in rows],[r['target']['ids'] for r in rows],control_config(c),True)
        terms,aux=separated_terms(logits,[r['target']['ids'] for r in rows],[r['target']['structure_mask'] for r in rows],self.option_ids,[r['natural_logq'] for r in rows])
        return logits,terms,aux
    @torch.no_grad()
    def teacher_metrics(self,control,c):
        sums={};records=[]
        for i in range(0,len(self.refs),4):
            rows=self.refs[i:i+4];logits,terms,aux=self.teacher_logits(control,rows,c)
            mask=torch.tensor([r['target']['structure_mask'] for r in rows],device=self.runner.device,dtype=torch.bool);slot=logits[~mask].float();lp=slot.log_softmax(-1);options=slot[:,self.option_ids];q=options.softmax(-1);mass=(options.logsumexp(-1)-slot.logsumexp(-1)).exp()
            for j,r in enumerate(rows):
                a='ABCD'.index(r['a0']);competitor=options[j].clone();competitor[a]=-torch.inf
                records.append({'sample_id':r['sample_id'],'a0':r['a0'],'p_a0':float(lp[j,self.option_ids[a]].exp()),'option_probabilities':q[j].tolist(),'legal_mass':float(mass[j]),'a0_logit_margin_over_best_other_option':float(options[j,a]-competitor.max())})
            for k,v in terms.items():sums[k]=sums.get(k,0.)+float(v)*len(rows)/len(self.refs)
        return {'context':'teacher-forced compact JSON answer prefix; full-vocabulary p_a0 and legal mass, not free-output confidence','losses':sums,'per_question':records}
    def gradient_probe(self,control,c,w):
        param=control.decoder if hasattr(control,'decoder') else control.direction
        gs=[];loss_values={}
        for key in ['format','answer']:
            total=torch.zeros_like(param);value=0.
            for i in range(0,len(self.probe_ids),4):
                rows=[self.refs[j] for j in self.probe_ids[i:i+4]];_,terms,_=self.teacher_logits(control,rows,c)
                loss=w['start']*terms['start']+w['wrap']*terms['wrap'] if key=='format' else w['answer']*terms['answer']
                grad=torch.autograd.grad(loss,param)[0];total+=grad.detach()*len(rows)/len(self.probe_ids);value+=float(loss.detach())*len(rows)/len(self.probe_ids)
            gs.append(total[0] if total.ndim==2 else total);loss_values[key]=value
        norms=[float(g.norm()) for g in gs];cos=float(torch.dot(*gs)/(gs[0].norm()*gs[1].norm()).clamp_min(1e-30))
        return {'fixed_training_indices':self.probe_ids,'weighted_loss_values':loss_values,'format_target_decoder_gradient_norm':norms[0],'answer_target_decoder_gradient_norm':norms[1],'cosine':cos,'angle_degrees':float(np.degrees(np.arccos(np.clip(cos,-1,1))))}
    def evaluate(self,control,arm,step,folder):
        c=self.beta if arm['kind']=='direction' else self.c;w=dict(self.weights);w['start']*=arm['format_multiplier'];w['wrap']*=arm['format_multiplier']
        result={'arm':arm['name'],'step':step,'c_or_beta':c,'kind':arm['kind']}
        for split in ['train','validation']:
            rows=self.generate(control,self.base[split],c);dump(folder/f'{split}_step{step}.json',rows)
            result['train' if split=='train' else 'dev']=evaluate_rows(self.base[split],rows,self.cfg['seed'],self.cfg['statistics']['bootstrap_samples'])
            result[split+'_perturbation']=perturbation(rows,arm['kind']=='direction')
        result['teacher']=self.teacher_metrics(control,c);result['gradient_probe']=self.gradient_probe(control,c,w)
        if arm['kind']=='sae':
            result['fidelity']=fidelity(self.runner,control,self.parent.evalpool,self.parent.evalvar)
            result['reconstruction_nll']=reconstruction_nll(self.runner,control,self.parent.texts,self.original_nll)
            f=result['fidelity'];result['fidelity_pass']=f['delta_FVU']<=.02 and abs(f['relative_L0_change'])<=.1 and result['reconstruction_nll']['delta_nll']<=.05
        else:result.update(fidelity=None,reconstruction_nll=None,fidelity_pass=None)
        d=result['dev'];result['behavior_pass']=d['delta_J']>=.1 and d['delta_A']>=-.03 and d['F']<=.05
        result['application_J90']=d['J']>=.9;result['train_format_degradation']=result['train']['J']<.95
        dump(folder/f'evaluation_step{step}.json',result);self.runner.control=None
        log(f'{arm["name"]} step{step}: train J={result["train"]["J"]:.4f} F={result["train"]["F"]:.4f} ({result["train"]["answer_errors"]}/128), dev J={d["J"]:.4f} F={d["F"]:.4f} A={d["A"]:.4f}')
        return result
    def update(self,control,w,batch_ids,c,opt):
        opt.zero_grad();stats={};parameters=list(control.parameters());before=[p.detach().clone() for p in parameters]
        for i in range(0,len(batch_ids),4):
            rows=[self.refs[j] for j in batch_ids[i:i+4]];_,terms,_=self.teacher_logits(control,rows,c);loss=weighted_objective(terms,w)
            (loss*len(rows)/len(batch_ids)).backward()
            for k,v in terms.items():stats[k]=stats.get(k,0.)+float(v.detach())*len(rows)/len(batch_ids)
        target=control.decoder[0] if hasattr(control,'decoder') else control.direction
        g=control.decoder.grad[0] if hasattr(control,'decoder') else control.direction.grad
        stats['target_decoder_gradient_norm']=float(g.norm());stats['gradient_norms']={k:float(p.grad.norm()) if p.grad is not None else 0. for k,p in control.named_parameters()}
        if not all(math.isfinite(v) for v in stats['gradient_norms'].values()):raise FloatingPointError(stats)
        norm=torch.nn.utils.clip_grad_norm_(parameters,self.cfg['grad_clip']);opt.step();control.project()
        stats.update(gradient_norm_before_clip=float(norm),clip_factor=min(1.,self.cfg['grad_clip']/(float(norm)+1e-6)),clipped=bool(norm>self.cfg['grad_clip']),parameter_update_norm=math.sqrt(sum(float((a.detach()-b).square().sum()) for a,b in zip(parameters,before))),learning_rate=opt.param_groups[0]['lr'])
        decoder_index=2 if hasattr(control,'decoder') else 0
        stats['target_decoder_update_norm']=float((parameters[decoder_index].detach()-before[decoder_index])[0].norm()) if hasattr(control,'decoder') else float((parameters[0].detach()-before[0]).norm())
        stats['weighted_total']=sum(stats[k]*w.get(k,0) for k in ['start','wrap','answer','legal','decision'])
        return stats
    def make_optimizer(self,control,lr):return torch.optim.AdamW(control.parameters(),lr=lr,weight_decay=0.)
    def checkpoint(self,path,control,opt,step,history,elapsed):
        counts=np.bincount(self.schedule[:step].reshape(-1),minlength=128)
        save(path,{'control':control.trainable_state(),'optimizer':opt.state_dict(),'step':step,'history':history,'elapsed_seconds':elapsed,'exposures':counts,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'schedule_hash':read(self.out/'schedule.json')['sha256'],'source_optimizer_exact_resume':False})
    def train(self,name):
        self.assert_inputs();assert read(self.out/'starting_audit.json')['passed'],'Starting audit failed'
        arm=next(a for a in self.cfg['arms'] if a['name']==name);folder=self.out/name;folder.mkdir(exist_ok=True)
        if (folder/'summary.json').exists():return read(folder/'summary.json')
        control=self.subset() if arm['kind']=='sae' else LearnableDirection(self.runner.sae,self.cfg['target']);start_step=500 if arm['kind']=='sae' else 0
        w=dict(self.weights);w['start']*=arm['format_multiplier'];w['wrap']*=arm['format_multiplier'];opt=self.make_optimizer(control,arm['lr'] if name!='B' else arm['lr_first500'])
        history=[];old_elapsed=0.;started=time.monotonic();latest=folder/'resume.pt'
        if latest.exists():
            state=torch.load(latest,map_location=self.runner.device,weights_only=False);control.load_trainable_state(state['control']);opt.load_state_dict(state['optimizer']);start_step=state['step'];history=state['history'];old_elapsed=state['elapsed_seconds']
            assert state['schedule_hash']==read(self.out/'schedule.json')['sha256'];torch.set_rng_state(state['torch_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu());random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        else:
            torch.manual_seed(self.cfg['seed']);random.seed(self.cfg['seed']);np.random.seed(self.cfg['seed'])
            save(folder/f'weights_step{start_step}.pt',control.trainable_state());self.checkpoint(latest,control,opt,start_step,history,0.)
        dump(folder/'effective_config.json',{'arm':arm,'weights':w,'c_or_beta':self.beta if name=='B' else self.c,'nominal_trainable_parameters':sum(p.numel() for p in control.parameters()),'parameter_shapes':{k:list(p.shape) for k,p in control.named_parameters()},'optimizer_reset':'at SAE warm-start500; B reset after own step500','source_optimizer_available':False})
        torch.cuda.reset_peak_memory_stats()
        if start_step in self.cfg['eval_steps'] and not (folder/f'evaluation_step{start_step}.json').exists():self.evaluate(control,arm,start_step,folder)
        initial_params={k:p.detach().clone() for k,p in control.named_parameters()}
        behavior_started=time.monotonic()
        for step in range(start_step+1,self.cfg['max_cumulative_steps']+1):
            stats=self.update(control,w,self.schedule[step-1],self.beta if name=='B' else self.c,opt);history.append(dict(step=step,**stats,elapsed_seconds=old_elapsed+time.monotonic()-started))
            if step==start_step+10:
                benchmark={'seconds_per_step_first10':(time.monotonic()-behavior_started)/10,'peak_gpu_GB':torch.cuda.max_memory_allocated()/1e9,'batch':8,'microbatch':4}
                dump(folder/'benchmark.json',benchmark);log(f'{name} benchmark {benchmark}')
            if name=='B' and step==500:opt=self.make_optimizer(control,arm['lr'])
            if step%self.cfg['save_every']==0:
                self.checkpoint(latest,control,opt,step,history,old_elapsed+time.monotonic()-started);dump(folder/'loss_history.json',history)
                log(f'{name} step{step}: start={stats["start"]:.4f} answer={stats["answer"]:.4f} lr={stats["learning_rate"]:g} update={stats["parameter_update_norm"]:.5f}')
            if step in self.cfg['eval_steps']:
                self.checkpoint(folder/f'checkpoint_step{step}.pt',control,opt,step,history,old_elapsed+time.monotonic()-started)
                save(folder/f'weights_step{step}.pt',control.trainable_state());self.evaluate(control,arm,step,folder)
        evaluations=[read(folder/f'evaluation_step{s}.json') for s in self.cfg['eval_steps']]
        paramchanges={k:{'norm':float((p.detach()-initial_params[k]).norm()),'nonzero_elements':int((p!=initial_params[k]).sum())} for k,p in control.named_parameters()}
        counts=np.bincount(self.schedule.reshape(-1),minlength=128);continuation=np.bincount(self.schedule[500:].reshape(-1),minlength=128)
        dump(folder/'exposures.json',{'rows':[{'sample_id':r['sample_id'],'first500_reconstructed':int(counts[i]-continuation[i]),'steps501_2000_actual':int(continuation[i]),'cumulative2000':int(counts[i])} for i,r in enumerate(self.refs)],'note':'A first500 reconstructed from verified V2 sampler code; V3 batches saved explicitly. B all2000 executed here.'})
        export=export_audit(control,folder/'final_full_sae.npz') if name!='B' else None
        plateau_result=plateau(evaluations,self.cfg['plateau'])
        summary={'arm':arm,'evaluations':evaluations,'plateau':plateau_result,'elapsed_seconds':old_elapsed+time.monotonic()-started,'peak_gpu_GB':torch.cuda.max_memory_allocated()/1e9,'updates_this_experiment':1500 if name!='B' else 2000,'clipped_fraction':float(np.mean([h['clipped'] for h in history])),'parameter_changes_this_process':paramchanges,'export_audit':export,'formal_test_accessed':False}
        dump(folder/'summary.json',summary);self.runner.control=None;return summary
    def audit(self):
        self.out.mkdir(parents=True,exist_ok=True)
        if (self.out/'config.yaml').exists():
            if yaml.safe_load((self.out/'config.yaml').read_text())!=self.cfg:raise ValueError('Use a new V3 output directory for a changed plan')
        else:(self.out/'config.yaml').write_text(yaml.safe_dump(self.cfg,sort_keys=False))
        source_files=[self.source/x for x in ['config.yaml','preparation_contract.json','data_splits.json','split_ids.json','behavior_references.json','train_baseline.json','validation_baseline.json','activation_cache.pt','replay_manifest.json','protocol.json','subset.json']]+list((self.source/'arms'/self.cfg['source_arm']).glob('*.pt'))+[Path(self.cfg['checkpoint']),self.source/'arms'/self.cfg['source_arm']/'arm.json']
        assert file_sha256(Path(self.cfg['checkpoint']))==self.cfg['checkpoint_sha256']
        hashes=signature(source_files);manifest={'hashes':hashes,'loss_weights':self.weights,'model':self.oldcfg['model'],'sae':self.oldcfg['sae'],'historical_training_source_hashes':read(self.source/'execution_audits/sae_oldP_c8_sae_a0_c8_sae_aligned_c4_before.json')['sources'],'current_sources':signature(Path('experiment/src').glob('*.py')),'config_hash':file_sha256(self.out/'config.yaml'),'optimizer_state_found':False,'warm_start_type':'weights only; optimizer reset identically in A1/A2/A3'}
        dump(self.out/'input_manifest.json',manifest);np.save(self.out/'batch_schedule.npy',self.schedule)
        dump(self.out/'schedule.json',{'sha256':file_sha256(self.out/'batch_schedule.npy'),'seed':self.cfg['sampling_seed'],'shape':list(self.schedule.shape),'indices_reference_ids':[r['sample_id'] for r in self.refs],'gradient_probe_indices':self.probe_ids})
        sub=self.subset();initial=self.subset(False);v2initial=torch.load(self.source/'arms'/self.cfg['source_arm']/'step0.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(v,v2initial[k]) for k,v in initial.trainable_state().items()),'V2 initialization not original SAE subset'
        with np.load(self.cfg['checkpoint']) as a:
            idx=sub.indices.cpu().numpy()
            for key,value in [('W_enc',sub.encoder.T),('W_dec',sub.decoder),('b_enc',sub.encoder_bias),('threshold',sub.threshold)]:
                expected=a[key][:,idx] if key=='W_enc' else a[key][idx]
                assert np.array_equal(value.detach().cpu().numpy(),expected),key
        dump(self.out/'parameter_audit.json',{'indices':self.indices,'trainable_names_shapes':{n:list(p.shape) for n,p in sub.named_parameters()},'nominal_count':sum(p.numel() for p in sub.parameters()),'ordinary_direction_count':int(self.runner.sae.d_model),'step0_matches_original_initialization':True,'full_npz_matches_step500_state_exact':True,'weights':self.weights,'optimizer_file_search':[p.name for p in (self.source/'arms'/self.cfg['source_arm']).iterdir() if 'optim' in p.name or 'resume' in p.name]})
        audit={'splits':{},'passed':True,'a0_policy':'fixed V2 references; no relabeling or filtering'}
        for split in ['train','validation']:
            base=self.base[split];baseline1=self.generate(None,base);baseline2=self.generate(None,base)
            warm1=self.generate(sub,base);warm2=self.generate(sub,base)
            historical=read(self.source/'arms'/self.cfg['source_arm']/('train_final_generation.json' if split=='train' else 'generation_step500_c8.json'))
            original=self.runner.sae;copycfg=dict(self.oldcfg['sae'],local_path=self.cfg['checkpoint'],sha256=self.cfg['checkpoint_sha256']);self.runner.sae=GemmaScopeSAE(copycfg,self.runner.device)
            full=self.generate(None,base,full=True);self.runner.sae=original
            def compare(a,b):return {'raw_matches':sum(x['raw_generated_token_ids']==y['raw_generated_token_ids'] for x,y in zip(a,b)),'answer_matches':sum(x['parsed_answer']==y['parsed_answer'] for x,y in zip(a,b)),'schema_matches':sum(x['format_valid']==y['format_valid'] for x,y in zip(a,b)),'n':len(a)}
            comparisons={'baseline_vs_V2':compare(baseline1,base),'baseline_repeat':compare(baseline1,baseline2),'warm_vs_V2':compare(warm1,historical),'warm_repeat':compare(warm1,warm2),'full_npz_vs_subset':compare(full,warm1)}
            for tag,rr in [('baseline',baseline1),('baseline_repeat',baseline2),('warm',warm1),('warm_repeat',warm2),('full_npz',full)]:dump(self.out/f'audit_{split}_{tag}.json',rr)
            audit['splits'][split]={'comparisons':comparisons,'baseline':evaluate_rows(base,baseline1),'warm':evaluate_rows(base,warm1)}
            repeat_ok=all(comparisons[k]['raw_matches']==len(base) for k in ['baseline_repeat','warm_repeat','full_npz_vs_subset'])
            metrics_ok=all(comparisons[k]['answer_matches']==len(base) and comparisons[k]['schema_matches']==len(base) for k in ['baseline_vs_V2','warm_vs_V2'])
            audit['passed'] &= repeat_ok and metrics_ok
            log(f'Starting audit {split}: {comparisons}')
        # Calibrate beta exactly once on frozen-original baseline prediction positions.
        hs=[];calrows=[];self.runner.control=None
        for row in self.base['train']:
            p=self.runner.tokenizer.encode(row['prompt'],add_special_tokens=True);y=row['raw_generated_token_ids'];h=capture_ids(self.runner,p+y)[len(p)-1:len(p)-1+len(y)];hs.append(h)
            calrows.extend({'sample_id':row['sample_id'],'kind':'prefill' if j==0 else 'decode','prediction_step':j} for j in range(len(h)))
        h=torch.cat(hs);z=self.runner.sae.encode_feature(h.to(self.runner.device),self.cfg['target']).detach().cpu().numpy();amplitude=np.abs(self.c-z);self.beta=float(np.median(amplitude))
        save(self.out/'calibration_activations.pt',h);dump(self.out/'calibration.json',{'beta':self.beta,'c':self.c,'direction_norm':float(self.runner.sae.W_dec[self.cfg['target']].norm()),'positions':len(h),'z_distribution':distribution(z),'abs_c_minus_z_distribution':distribution(amplitude),'rows':[dict(r,z=float(v),abs_c_minus_z=float(d)) for r,v,d in zip(calrows,z,amplitude)]})
        dump(self.out/'starting_audit.json',audit)
        if not audit['passed']:raise RuntimeError('Starting reproducibility gate failed; investigate before training')
        self.assert_inputs();log('V3 starting gate passed, all fixed references retained')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiment/configs/sae_line_v3_diagnostics.yaml');p.add_argument('--out',required=True);p.add_argument('--audit',action='store_true');p.add_argument('--arm',choices=['A1','A2','A3','B']);a=p.parse_args();cfg=yaml.safe_load(Path(a.config).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    exp=Experiment(cfg,out);name='audit' if a.audit else a.arm
    if not name:raise ValueError('Choose --audit or --arm')
    snapshots=out/'execution_audits'/name;snapshots.mkdir(parents=True,exist_ok=True)
    for path in Path('experiment/src').glob('*.py'):shutil.copyfile(path,snapshots/path.name)
    before=exp.runner.weight_fingerprint();dump(snapshots/'before.json',{'sha256':before,'sources':signature(Path('experiment/src').glob('*.py'))})
    if a.audit:exp.audit()
    else:exp.train(a.arm)
    after=exp.runner.weight_fingerprint();assert before==after,'Frozen original weights changed';dump(snapshots/'after.json',{'sha256':after,'exact_match':True})
    log(f'V3 {name} complete; frozen original weights match')
