"""V4 one frozen-model steering direction, fixed 4000 updates at each data scale."""
import argparse,math,platform,random,time,shutil
from pathlib import Path
import numpy as np
import torch,yaml
from .v4_data_scale_utils import read,dump,sha,learning_rate,metrics,candidate,budget
from .prepare_v4_data_scale import generate
from .behavior_training_model import BehaviorTrainingRunner
from .behavior_objective_v2 import separated_terms
from .trainable_sae_subset import LearnableDirection,tensor_hash
from .prepare_behavior_training import log


def save(path,x):
    tmp=path.with_name(path.name+'.tmp');torch.save(x,tmp);tmp.replace(path)

def loss_terms(runner,control,rows,beta,option_ids):
    runner.control=control
    ys=[r['target']['ids'] for r in rows]
    logits,_=runner.batch_forward([r['prompt'] for r in rows],ys,dict(mode='direction',feature=10760,c=beta,u=1.),True)
    # The V3 start/wrap/answer computation is reused exactly. The reference argument
    # serves only its unused decision diagnostic; V4 does not supervise distributions.
    terms,aux=separated_terms(logits,ys,[r['target']['structure_mask'] for r in rows],option_ids,[[math.log(.25)]*4]*len(rows))
    return {k:terms[k] for k in ['start','wrap','answer']},aux


class Run:
    def __init__(self,cfg,out,n):
        self.cfg=cfg;self.out=out;self.n=n;self.folder=out/f'n{n}';self.folder.mkdir(exist_ok=True)
        assert n in cfg['scales'];assert read(out/'preparation_complete.json')['status']=='READY'
        assert yaml.safe_load((out/'config.yaml').read_text())==cfg
        self.manifest=read(out/'input_manifest.json');self.check_inputs()
        torch.set_num_threads(8);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
        self.runner=BehaviorTrainingRunner(cfg);self.control=LearnableDirection(self.runner.sae,cfg['target']);self.runner.control=self.control
        self.initial=self.control.trainable_state();self.before=self.runner.weight_fingerprint()
        assert self.before==self.manifest['model_fingerprint'];assert tensor_hash(self.control.direction)==self.manifest['initial_direction_tensor_sha256']
        assert all(not p.requires_grad for p in self.runner.model.parameters())
        self.refs=read(out/'references.json');self.rows=self.refs['rows'][:n];self.option_ids=self.refs['option_ids'];self.base=read(out/'train_baseline.json')[:n];self.dev=read(out/'dev_baseline.json')
        self.schedule=np.load(out/f'batch_schedule_{n}.npy');self.beta=cfg['beta'];self.ic=dict(mode='direction',feature=cfg['target'],c=self.beta,u=1.)
        opts=cfg['optimizer'];self.opt=torch.optim.AdamW(self.control.parameters(),lr=.01,betas=tuple(opts['betas']),eps=opts['eps'],weight_decay=opts['weight_decay'])
        self.start=0;self.history=[];self.elapsed_prior=0.;self.train_time=0.
        self.sources={str(p):sha(p) for p in sorted(Path('experiment/src').glob('*.py'))}
        checkpoint=self.folder/'resume.pt'
        if checkpoint.exists():
            x=torch.load(checkpoint,map_location='cpu',weights_only=False);assert x['input_manifest_sha256']==sha(out/'input_manifest.json');assert x['runtime_sources']==self.sources
            self.control.load_trainable_state(x['control']);self.opt.load_state_dict(x['optimizer']);self.start=x['step'];self.history=x['history'];self.elapsed_prior=x['elapsed_seconds'];self.train_time=x['train_seconds'];torch.set_rng_state(x['torch_rng']);torch.cuda.set_rng_state(x['cuda_rng']);random.setstate(x['python_rng']);np.random.set_state(x['numpy_rng'])
        self.started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    def check_inputs(self):
        for group in ['inputs','reused_v3_sources','source_data','tokenizer_files']:
            for p,h in self.manifest[group].items():assert sha(p)==h,(group,p,'changed')
    def checkpoint(self,step,name='resume.pt'):
        save(self.folder/name,dict(control=self.control.trainable_state(),optimizer=self.opt.state_dict(),step=step,history=self.history,elapsed_seconds=self.elapsed_prior+time.monotonic()-self.started,train_seconds=self.train_time,exposures=np.bincount(self.schedule[:step].reshape(-1),minlength=self.n),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),runtime_sources=self.sources,input_manifest_sha256=sha(self.out/'input_manifest.json'),schedule_sha256=sha(self.out/f'batch_schedule_{self.n}.npy'),optimizer_reset=False))
    @torch.no_grad()
    def teacher(self):
        result={'start':0.,'wrap':0.,'answer':0.};records=[]
        for i in range(0,self.n,4):
            part=self.rows[i:i+4];terms,aux=loss_terms(self.runner,self.control,part,self.beta,self.option_ids)
            for k,t in terms.items():result[k]+=float(t)*len(part)/self.n
        result['total']=sum(result.values());return result
    def evaluate(self,step):
        path=self.folder/f'evaluation_step{step}.json'
        if path.exists():return read(path)
        started=time.monotonic();self.runner.control=self.control
        tr=generate(self.runner,self.base,self.ic);dev=generate(self.runner,self.dev,self.ic)
        dump(self.folder/f'train_step{step}.json',tr);dump(self.folder/f'dev_step{step}.json',dev)
        mtrain=metrics(self.base,tr);mdev=metrics(self.dev,dev);teacher=self.teacher()
        norms=[e['delta_norm'] for rows in [tr,dev] for r in rows for e in r['intervention_events']]
        assert norms and max(abs(x-self.beta) for x in norms)<1e-4
        result=dict(n_train=self.n,step=step,train=mtrain,dev=mdev,train_loss=teacher,behavior_budget_pass=budget(mdev),direction_norm=float(self.control.direction.norm()),beta=self.beta,observed_delta_norm={'min':min(norms),'max':max(norms),'n_active_positions':len(norms)},evaluation_seconds=time.monotonic()-started,train_seconds=self.train_time,elapsed_seconds=self.elapsed_prior+time.monotonic()-self.started)
        dump(path,result);log(f'n{self.n} step{step}: train J={mtrain["J"]:.4f} F={mtrain["F"]:.4f}; dev J={mdev["J"]:.4f} F={mdev["F"]:.4f}, A={mdev["A"]:.4f}; answer loss={teacher["answer"]:.4f}')
        return result
    def benchmark(self):
        # Resource-only forward/backward on longest registered training microbatch;
        # no optimizer step and no mutation of model/control or data selection.
        part=sorted(self.rows,key=lambda r:r['prompt_tokens'],reverse=True)[:4];elapsed=[]
        for _ in range(2):
            self.opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.monotonic();terms,_=loss_terms(self.runner,self.control,part,self.beta,self.option_ids);sum(terms.values()).backward();torch.cuda.synchronize();elapsed.append(time.monotonic()-start)
        grad=float(self.control.direction.grad.norm());assert math.isfinite(grad) and grad>0
        assert all(p.grad is None and not p.requires_grad for p in self.runner.model.parameters())
        self.opt.zero_grad(set_to_none=True);assert tensor_hash(self.control.direction)==self.manifest['initial_direction_tensor_sha256']
        result=dict(kind='resource dry forward/backward; zero optimizer updates',longest_microbatch_prompt_tokens=[r['prompt_tokens'] for r in part],seconds_per_microbatch=elapsed,pessimistic_4000_update_seconds=elapsed[-1]*2*4000,peak_gpu_GB=torch.cuda.max_memory_allocated()/1e9,gpu_total_GB=torch.cuda.get_device_properties(self.runner.device).total_memory/1e9,finite_nonzero_gradient=grad,only_trainable_parameter='direction',trainable_parameter_count=2304)
        dump(self.folder/'resource_benchmark.json',result);log(f'n{self.n} resource benchmark: {result}')
    def update(self,step):
        start=time.monotonic();lr=learning_rate(step)
        for group in self.opt.param_groups:group['lr']=lr
        self.opt.zero_grad(set_to_none=True);old=self.control.direction.detach().clone();parts={'start':0.,'wrap':0.,'answer':0.};padded=0;real=0
        for i in range(0,8,4):
            rows=[self.rows[j] for j in self.schedule[step-1,i:i+4]];terms,_=loss_terms(self.runner,self.control,rows,self.beta,self.option_ids)
            (.5*sum(terms.values())).backward()
            for k,t in terms.items():parts[k]+=.5*float(t.detach())
            lengths=[r['prompt_tokens']+len(r['target']['ids'])-1 for r in rows];padded+=max(lengths)*len(rows);real+=sum(lengths)
        grad=float(self.control.direction.grad.norm());assert math.isfinite(grad) and all(math.isfinite(v) for v in parts.values())
        norm=float(torch.nn.utils.clip_grad_norm_(self.control.parameters(),self.cfg['optimizer']['grad_clip']));self.opt.step();self.control.project()
        assert torch.isfinite(self.control.direction).all()
        update=float((self.control.direction.detach()-old).norm());elapsed=time.monotonic()-start;self.train_time+=elapsed
        return dict(step=step,learning_rate=lr,**parts,total=sum(parts.values()),gradient_norm_before_clip=norm,clipped=norm>1,clip_factor=min(1.,1/(norm+1e-6)),parameter_update_norm=update,direction_norm=float(self.control.direction.norm()),adam_step=int(self.opt.state[self.control.direction]['step']),forward_tokens_nonpadding=real,forward_tokens_padded=padded,train_update_seconds=elapsed)
    def run(self):
        if (self.folder/'summary.json').exists():return read(self.folder/'summary.json')
        snapshots=self.folder/'source_snapshot';snapshots.mkdir(exist_ok=True)
        for p in self.sources:
            target=snapshots/Path(p).name
            if not target.exists():shutil.copyfile(p,target)
        dump(self.folder/'runtime_before.json',dict(sources=self.sources,model_fingerprint=self.before,initial_direction_tensor_sha256=self.manifest['initial_direction_tensor_sha256'],software={'python':platform.python_version(),'torch':torch.__version__},gpu=torch.cuda.get_device_name(),determinism=self.cfg['determinism']))
        if self.start==0:self.benchmark();save(self.folder/'weights_step0.pt',self.initial);self.checkpoint(0)
        if self.start in self.cfg['eval_steps']:self.evaluate(self.start)
        for step in range(self.start+1,4001):
            self.history.append(self.update(step))
            if step%100==0:
                self.checkpoint(step);dump(self.folder/'loss_history.json',self.history);log(f'n{self.n} step{step}/4000 lr={learning_rate(step):.7f} answer={self.history[-1]["answer"]:.4f}')
            if step in self.cfg['eval_steps']:
                self.checkpoint(step,f'checkpoint_step{step}.pt');save(self.folder/f'weights_step{step}.pt',self.control.trainable_state());self.evaluate(step)
        evals=[read(self.folder/f'evaluation_step{s}.json') for s in self.cfg['eval_steps']]
        # Actual trained direction loaded anew, fixed same dev batch, no test questions.
        reloaded=LearnableDirection(self.runner.sae,self.cfg['target']);reloaded.load_trainable_state(torch.load(self.folder/'weights_step4000.pt',map_location=self.runner.device,weights_only=True));self.runner.control=reloaded
        replay=generate(self.runner,self.dev[:8],self.ic);saved=read(self.folder/'dev_step4000.json')[:8]
        matches=sum(a['raw_generated_token_ids']==b['raw_generated_token_ids'] for a,b in zip(replay,saved));assert matches==8
        zero=generate(self.runner,self.dev,dict(self.ic,u=0.));zero_matches=sum(a['raw_generated_token_ids']==b['raw_generated_token_ids'] for a,b in zip(zero,self.dev));assert zero_matches==128
        dump(self.folder/'reload_first8.json',replay);dump(self.folder/'final_dev_u0.json',zero)
        audit=dict(reloaded_vs_saved_tokens_matches=matches,n_replay=8,trained_u0_vs_baseline_matches=zero_matches,n_u0=128,direction_norm=float(reloaded.direction.norm()),beta=self.beta,optimizer_step_final=int(self.opt.state[self.control.direction]['step']),frozen_lm_no_gradients=all(p.grad is None and not p.requires_grad for p in self.runner.model.parameters()))
        assert audit['optimizer_step_final']==4000 and audit['frozen_lm_no_gradients']
        self.runner.control=None;after=self.runner.weight_fingerprint();assert self.before==after;self.check_inputs()
        dump(self.folder/'runtime_after.json',dict(model_fingerprint=after,frozen_exact_match=True));dump(self.folder/'final_reload_audit.json',audit)
        counts=np.bincount(self.schedule.reshape(-1),minlength=self.n);assert counts.sum()==32000
        dump(self.folder/'exposures.json',dict(total=int(counts.sum()),mean=float(counts.mean()),minimum=int(counts.min()),maximum=int(counts.max()),rows=[dict(sample_id=r['sample_id'],count=int(c)) for r,c in zip(self.rows,counts)]))
        selected=candidate(evals)
        result=dict(n_train=self.n,steps=4000,updates=4000,evaluations=evals,selected_step=None if selected is None else selected['step'],has_high_format_candidate=selected is not None,selected_budget_pass=selected is not None and budget(selected['dev']),train_seconds=self.train_time,total_elapsed_seconds=self.elapsed_prior+time.monotonic()-self.started,peak_gpu_GB=torch.cuda.max_memory_allocated()/1e9,training_forward_tokens_nonpadding=sum(h['forward_tokens_nonpadding'] for h in self.history),training_forward_tokens_padded=sum(h['forward_tokens_padded'] for h in self.history),clipped_fraction=float(np.mean([h['clipped'] for h in self.history])),final_audit=audit,formal_test_accessed=False)
        dump(self.folder/'summary.json',result);log(f'n{self.n} COMPLETE selected={result["selected_step"]}, budget_pass={result["selected_budget_pass"]}')
        return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiment/configs/neurosep_v4_data_scale.yaml');p.add_argument('--out',required=True);p.add_argument('--n',type=int,required=True);a=p.parse_args();cfg=yaml.safe_load(Path(a.config).read_text());Run(cfg,Path(a.out),a.n).run()
