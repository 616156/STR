"""Bounded causal diagnostics on old discovery/train only; no confirmatory test."""
import argparse,copy,json,time,math,hashlib
from pathlib import Path
import numpy as np
import torch,yaml
import torch.nn.functional as F
from transformers import StoppingCriteria
from .behavior_training_model import BehaviorTrainingRunner
from .behavior_training_data import task_prompt
from .behavior_losses import structure_tokens,option_distribution,preservation_loss,representation_loss
from .trainable_sae_subset import TrainableSAESubset,LearnableDirection
from .train_behavior_sae import Trainer,read,control_config,fidelity,reconstruction_nll,export_audit
from .prepare_behavior_training import generate,log
from .sae_metrics import score,paired
from .rank_sae_features import dump

class FreeDelta(torch.nn.Module):
    def __init__(self,base,c):super().__init__();self.vector=torch.nn.Parameter(base.W_dec[10760].clone()*c)
    def delta(self,h,c,mode='clamp',u=1.):return self.vector.expand_as(h.float())*u
    def project(self):pass
    def trainable_state(self):return {k:v.detach().cpu().clone() for k,v in self.state_dict().items()}
    def load_trainable_state(self,state):self.load_state_dict(state)

class FirstAnswerLine(StoppingCriteria):
    def __init__(self,tok,promptlen,n,device):
        self.tok=tok;self.promptlen=promptlen;self.done=torch.zeros(n,device=device,dtype=torch.bool);self.records=[None]*n
    @staticmethod
    def parse(tok,ids):
        eos=tok.eos_token_id;end=ids.index(eos) if eos in ids else len(ids);text=tok.decode(ids[:end],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        offset=0;body=None
        for line in text.splitlines(keepends=True):
            if line.strip():
                if line.endswith('\n') or line.endswith('\r'):body=line.rstrip('\r\n');reason='first_nonempty_line';break
                if eos in ids:body=line;reason='eos';break
                if len(ids)>=64:body=line;reason='max_new_tokens';break
                return None
            offset+=len(line)
        if body is None:
            if eos not in ids and len(ids)<64:return None
            body=text;reason='eos' if eos in ids else 'max_new_tokens'
        return {'answer_text':body,'raw_generated_text':tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),'raw_generated_token_ids':list(ids),'stop_reason':reason,'truncated':reason=='max_new_tokens','completed_normally':reason!='max_new_tokens','leading_blank_prefix_characters':offset}
    def __call__(self,ids,scores,**kwargs):
        for i,seq in enumerate(ids[:,self.promptlen:].tolist()):
            if self.records[i] is None:
                r=self.parse(self.tok,seq)
                if r is not None:self.records[i]=r;self.done[i]=True
        return self.done.clone()

@torch.no_grad()
def line_generate(runner,prompts):
    encoded=runner.tokenizer(prompts,return_tensors='pt',padding=True).to(runner.device)
    criterion=FirstAnswerLine(runner.tokenizer,encoded.input_ids.shape[1],len(prompts),runner.device)
    runner.model.generate(**encoded,do_sample=False,max_new_tokens=64,use_cache=True,pad_token_id=runner.tokenizer.pad_token_id,eos_token_id=runner.tokenizer.eos_token_id,logits_to_keep=1,stopping_criteria=[criterion])
    assert all(r is not None for r in criterion.records);return criterion.records

class Debug:
    def __init__(self,dcfg,out):
        self.dcfg=dcfg;self.out=out;out.mkdir(parents=True,exist_ok=True);self.source=Path(dcfg['source_run']);self.cfg=yaml.safe_load((self.source/'config.yaml').read_text());self.cfg['model']['device']=dcfg['device']
        torch.set_num_threads(8);torch.manual_seed(dcfg['seed']);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
        self.runner=BehaviorTrainingRunner(self.cfg);self.runner.model.set_attn_implementation('eager');self.trainer=Trainer(self.cfg,self.source,self.runner);self.s=self.trainer.s
        self.samples={s.id:s for s in self.trainer.splits['train']};refs=self.trainer.refs
        chosen=[]
        for a in 'ABCD':chosen+=sorted([r for r in refs['rows'] if r['a0']==a],key=lambda r:(len(self.runner.tokenizer.encode(r['prompt'])),r['sample_id']))[:2]
        assert len(chosen)==dcfg['sample_count'];self.rows=copy.deepcopy(chosen);self.questions=[self.samples[r['sample_id']] for r in chosen]
        self.option_ids=refs['option_ids'];self.prefix_ids=refs['prefix_ids']
        (out/'config.yaml').write_text(yaml.safe_dump(dcfg,sort_keys=False));dump(out/'sample_selection.json',{'rows':self.rows,'note':'Old train only; shortest prompts within old a0 classes; no gold filtering; no new test access'})
    def make(self,arm):
        if arm['type']=='sae':return self.trainer.subset()
        if arm['type']=='free_delta':return FreeDelta(self.runner.sae,self.s*arm['c_multiplier'])
        return LearnableDirection(self.runner.sae)
    def gen(self,control=None,c=None,kind='minimal'):
        self.runner.control=control;records=[]
        for start in range(0,len(self.questions),8):
            prompts=[r['prompt'] for r in self.rows[start:start+8]] if kind=='minimal' else [task_prompt(s,self.cfg,kind) for s in self.questions[start:start+8]]
            conf=None if control is None else control_config(c,'full' if isinstance(control,TrainableSAESubset) else 'direction')
            for s,p,r in zip(self.questions[start:start+8],prompts,self.runner.generate_records(prompts,conf)):
                records.append(dict(sample_id=s.id,prompt=p,**r,**score(r['answer_text'],s.answer,r['truncated'])))
        return records
    def protocol(self):
        output={};samples=self.trainer.splits['discovery'];self.runner.control=None
        for candidate in self.dcfg['protocol_diagnostics']['candidates']:
            prompts=[task_prompt(s,self.cfg) for s in samples]
            if candidate=='one_line_instruction_first_line':
                prompts=[p.replace('回答结束后，换行输出 <END_ANSWER>。该标记用于结束本题回答。','只输出一行答案，不作解释。') for p in prompts]
            rows=[]
            for start in range(0,len(samples),8):
                generated=self.runner.generate_records(prompts[start:start+8]) if candidate=='original_marker' else line_generate(self.runner,prompts[start:start+8])
                for s,p,r in zip(samples[start:start+8],prompts[start:start+8],generated):rows.append(dict(sample_id=s.id,prompt=p,**r,**score(r['answer_text'],s.answer,r['truncated'])))
            m=paired(rows,rows);m['completion_rate']=float(np.mean([r['completed_normally'] for r in rows]));m['protocol_gate_pass']=m['completion_rate']>=.9 and m['baseline_extractable']>=.8;output[candidate]=m;dump(self.out/f'protocol_{candidate}.json',rows);log(f'Protocol {candidate}: {m}')
        dump(self.out/'protocol_summary.json',output)
    def prepare(self):
        if (self.out/'references.json').exists():
            ref=read(self.out/'references.json');self.rows=ref['rows'];self.base=read(self.out/'train8_baseline.json');return
        self.protocol();self.base=self.gen();repeat=self.gen();dump(self.out/'train8_baseline.json',self.base)
        matches=sum(a['raw_generated_token_ids']==b['raw_generated_token_ids'] for a,b in zip(self.base,repeat));assert matches==8,'Deterministic baseline did not repeat'
        audit={'raw_repeat_matches':matches,'n':8,'attention':self.runner.model.config._attn_implementation,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'old_a0_disagreements':[],'a0_policy':'frozen original logged a0; recomputation drift is disclosed, not used to replace labels or resample questions'}
        for row,b in zip(self.rows,self.base):
            if row['a0']!=b['parsed_answer']:audit['old_a0_disagreements'].append({'id':row['sample_id'],'old':row['a0'],'current':b['parsed_answer']})
            # Keep the eight preregistered old train references; a later backend replay
            # may lose extractability by continuing into another question. No gold substitution.
            row['target']=structure_tokens(self.runner.tokenizer,row['a0'],self.cfg['stop']['literal'])
        for slot,ids in enumerate(self.prefix_ids):
            with torch.no_grad():logits,_=self.runner.batch_forward([r['prompt'] for r in self.rows],[ids]*8);q,m=option_distribution(logits[:,0],self.option_ids)
            for i,row in enumerate(self.rows):row['slot_logq'][slot]=q[i].tolist();row['slot_logmass'][slot]=float(m[i])
        dump(self.out/'determinism.json',audit);dump(self.out/'references.json',{'rows':self.rows});dump(self.out/'train8_strong.json',self.gen(kind='strong'));log('Fixed eight diagnostic samples and rebuilt same-backend content references')
    def teacher(self,control,c,rows=None):
        rows=self.rows if rows is None else rows;self.runner.control=control
        config=control_config(c,'full' if isinstance(control,TrainableSAESubset) else 'direction')
        ys=[r['target']['ids'] for r in rows];logits,delta=self.runner.batch_forward([r['prompt'] for r in rows],ys,config,True)
        labels=torch.tensor(ys,device=self.runner.device);mask=torch.tensor([r['target']['structure_mask'] for r in rows],device=self.runner.device)
        ce=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),labels.reshape(-1),reduction='none').reshape(labels.shape)
        return logits,ce,mask,delta
    def grad_audit(self):
        if (self.out/'gradient_audit.json').exists():return
        result={}
        for stage in ['initial','warmup','final']:
            sub=self.trainer.subset()
            if stage!='initial':sub.load_trainable_state(torch.load(self.source/'full'/('step0.pt' if stage=='warmup' else 'step500.pt'),weights_only=True))
            self.runner.control=sub;params=list(sub.parameters());names=[n for n,p in sub.named_parameters()];vectors={};summary={}
            def collect(name,loss,retain=False):
                gs=torch.autograd.grad(loss,params,allow_unused=True,retain_graph=retain);flat=torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(params,gs)]).detach();vectors[name]=flat
                summary[name]={'value':float(loss.detach()),'norm':float(flat.norm()),'blocks':{n:float(g.norm()) if g is not None else 0. for n,g in zip(names,gs)},'target_encoder_norm':float(gs[0][0].norm()) if gs[0] is not None else 0.,'target_decoder_norm':float(gs[2][0].norm()) if gs[2] is not None else 0.}
            logits,ce,mask,delta=self.teacher(sub,self.s*2)
            collect('first',ce[:,0].mean(),True);collect('json_rest',ce[:,[1,2,4]].mean(),True);collect('boundary',ce[:,5:].mean(),True);collect('T',ce[mask].mean(),True);collect('delta',delta)
            for slot,ids in enumerate(self.prefix_ids):
                logits,_=self.runner.batch_forward([r['prompt'] for r in self.rows],[ids]*8,control_config(self.s*2))
                q=torch.tensor([r['slot_logq'][slot] for r in self.rows],device=self.runner.device);m=torch.tensor([r['slot_logmass'][slot] for r in self.rows],device=self.runner.device)
                collect('P'+str(slot),preservation_loss(logits[:,0],q,m,self.option_ids))
            pair=self.trainer.repr['train'];pre=sub.pre(pair)[...,0];collect('R',representation_loss(pre[:,0],pre[:,1],sub.threshold[0],self.trainer.cache['temperature'],self.trainer.cache['margin']))
            idx=torch.arange(512,device=self.runner.device)*37%len(self.trainer.train['h']);h=self.trainer.train['h'][idx];collect('rec',(sub.reconstruct(h,self.trainer.train['frozen_part'][idx])-h).square().sum(-1).mean()/self.trainer.var)
            weighted={'R':.1*vectors['R'],'rec':vectors['rec'],'P':.5*(vectors['P0']+vectors['P1']),'delta':.01*vectors['delta']}
            cos={k:float(torch.dot(vectors['T'],v)/(vectors['T'].norm()*v.norm()).clamp_min(1e-12)) for k,v in weighted.items()}
            # Local finite-difference check: logits-to-delta path, using a shared unconstrained residual.
            free=FreeDelta(self.runner.sae,self.s*2);logits,ce,mask,delta=self.teacher(free,self.s*2);g=torch.autograd.grad(ce[:,0].mean(),free.vector)[0];direction=g/g.norm();initial=free.vector.detach().clone();fd=[]
            for eps in [.1,.5]:
                vals=[]
                for sign in [-1,1]:
                    with torch.no_grad():free.vector.copy_(initial+sign*eps*direction);_,ce,_,_=self.teacher(free,self.s*2);vals.append(float(ce[:,0].mean()))
                fd.append({'epsilon':eps,'central_difference':(vals[1]-vals[0])/(2*eps),'autograd_directional':float(g.norm())})
            result[stage]={'loss_gradients':summary,'cosine_T_vs_weighted_constraint':cos,'weighted_constraint_norms':{k:float(v.norm()) for k,v in weighted.items()},'finite_difference_free_delta':fd};log(f'Gradient audit {stage} complete')
        self.runner.control=None;dump(self.out/'gradient_audit.json',result)
    def evaluate_arm(self,control,arm,step,folder):
        c=self.s*arm['c_multiplier'];rows=self.gen(control,c);m=paired(self.base,rows);m['a0_match_rate']=sum(r['parsed_answer']==b['a0'] for r,b in zip(rows,self.rows))/len(rows)
        with torch.no_grad():
            logits,ce,mask,delta=self.teacher(control,c);labels=torch.tensor([r['target']['ids'][0] for r in self.rows],device=self.runner.device)
            first=float((logits[:,0].argmax(-1)==labels).float().mean());nll=float(ce[:,0].mean());lt=float(ce[mask].mean())
            effnorm=float(control.vector.norm()) if isinstance(control,FreeDelta) else c*float(control.decoder[0].norm() if isinstance(control,TrainableSAESubset) else control.direction.norm())
        e={'step':step,**m,'first_target_top1_rate':first,'first_target_nll':nll,'structure_loss':lt,'relative_perturbation':float(delta),'nominal_delta_norm':effnorm}
        dump(folder/f'generation_step{step}.json',rows);log(f'{arm["name"]} step{step}: J={m["J"]:.3f} A={m["A"]:.3f} F={m["F"]:.3f}, first={first:.3f}, nll={nll:.3f}, norm={effnorm:.2f}');return e
    def train_arm(self,arm):
        folder=self.out/arm['name'];folder.mkdir(exist_ok=True)
        if (folder/'summary.json').exists():return read(folder/'summary.json')
        torch.manual_seed(self.dcfg['seed']);control=self.make(arm);opt=torch.optim.AdamW(control.parameters(),lr=arm['lr'],weight_decay=0);c=self.s*arm['c_multiplier'];history=[];evals=[];started=time.monotonic();torch.cuda.reset_peak_memory_stats()
        evals.append(self.evaluate_arm(control,arm,0,folder))
        for step in range(1,self.dcfg['capacity']['steps']+1):
            opt.zero_grad();stats={'target':0.,'preserve':0.}
            for offset in [0,4]:
                rows=self.rows[offset:offset+4];logits,ce,mask,delta=self.teacher(control,c,rows);loss=ce[mask].mean();stats['target']+=float(loss.detach())*.5
                if arm.get('answer_loss',0):
                    answer_loss=ce[:,3].mean();loss=loss+arm['answer_loss']*answer_loss;stats['answer_nll']=stats.get('answer_nll',0)+float(answer_loss.detach())*.5
                if arm['preserve']:loss=loss+.01*delta
                (loss*.5).backward();del logits,ce,mask,delta,loss
                if arm['preserve']:
                    for slot,ids in enumerate(self.prefix_ids):
                        self.runner.control=control;logits,_=self.runner.batch_forward([r['prompt'] for r in rows],[ids]*4,control_config(c))
                        q=torch.tensor([r['slot_logq'][slot] for r in rows],device=self.runner.device);m=torch.tensor([r['slot_logmass'][slot] for r in rows],device=self.runner.device)
                        lp=preservation_loss(logits[:,0],q,m,self.option_ids);(.25*arm['preserve']*lp).backward();stats['preserve']+=float(lp.detach())*.25
            if arm['replay']:
                idx=torch.randint(len(self.trainer.train['h']),(512,),device=self.runner.device);extra,vals=self.trainer.replay_loss(control,idx,.001);extra.backward();stats.update(vals)
            norm=torch.nn.utils.clip_grad_norm_(control.parameters(),1.);opt.step();control.project();history.append({'step':step,**stats,'grad_norm':float(norm)})
            if step%50==0:log(f'{arm["name"]}: {step}/500 target={stats["target"]:.4f}')
            if step%self.dcfg['capacity']['evaluate_every']==0:
                torch.save(control.trainable_state(),folder/f'step{step}.pt');evals.append(self.evaluate_arm(control,arm,step,folder));dump(folder/'evaluations.json',evals);dump(folder/'loss_history.json',history)
        fid=fidelity(self.runner,control,self.trainer.evalpool,self.trainer.evalvar) if isinstance(control,TrainableSAESubset) else None
        audit=export_audit(control,folder/'final_full_sae.npz') if isinstance(control,TrainableSAESubset) else None
        finalrows=read(folder/f'generation_step{self.dcfg["capacity"]["steps"]}.json');repeat=self.gen(control,c);matches=sum(a['raw_generated_token_ids']==b['raw_generated_token_ids'] for a,b in zip(finalrows,repeat));dump(folder/'repeat_generation.json',repeat)
        summary={'arm':arm,'evaluations':evals,'final':evals[-1],'max_train_J':max(e['J'] for e in evals),'fidelity':fid,'export_audit':audit,'elapsed_seconds':time.monotonic()-started,'peak_gpu_GB':torch.cuda.max_memory_allocated()/1e9,'repeat_raw_matches':matches,'n':8,'diagnostic_not_generalization':True};dump(folder/'summary.json',summary);self.runner.control=None;return summary
    def strength_probe(self):
        if (self.out/'strength_probe.json').exists():return
        results=[]
        for stage in ['initial','old_full_final']:
            sub=self.trainer.subset()
            if stage!='initial':sub.load_trainable_state(torch.load(self.source/'full'/'step500.pt',weights_only=True))
            for mult in self.dcfg['capacity']['strength_probe_multipliers']:
                arm={'name':stage,'c_multiplier':mult};folder=self.out/'strength_probe';folder.mkdir(exist_ok=True)
                # Unique output filename includes stage and multiplier; no checkpoint selection on test.
                rows=self.gen(sub,self.s*mult)
                with torch.no_grad():logits,ce,mask,delta=self.teacher(sub,self.s*mult)
                m=paired(self.base,rows);results.append({'stage':stage,'c_multiplier':mult,**m,'first_nll':float(ce[:,0].mean()),'first_top1':float((logits[:,0].argmax(-1)==9766).float().mean()),'relative_perturbation':float(delta)});dump(folder/f'{stage}_c{mult}.json',rows)
        dump(self.out/'strength_probe.json',results);self.runner.control=None;log('Original/full-final strength sweep complete')
    def run(self,phase):
        before=self.runner.weight_fingerprint();dump(self.out/'frozen_before.json',{'sha256':before})
        self.prepare()
        if phase in ['all','diagnostics']:self.grad_audit();self.strength_probe()
        if phase in ['followup','answer_followup','answer_direction','answer_sae']:
            section='gradient_followup' if phase=='followup' else 'answer_followup'
            for arm in self.dcfg[section]['arms']:
                if phase=='answer_direction' and arm['type']!='direction':continue
                if phase=='answer_sae' and arm['type']!='sae':continue
                self.train_arm(arm)
            if phase in ['answer_followup','answer_sae']:
                sae_path=self.out/'large_SAE_TP'/'summary.json'
                if sae_path.exists() and read(sae_path)['max_train_J']>=.75:
                    self.train_arm({'name':'large_SAE_full','type':'sae','lr':.01,'c_multiplier':8,'preserve':1,'replay':True})
            summaries=[read(p) for p in self.out.glob('*/summary.json')]
            dump(self.out/'summary.json',{'arms':summaries,'formal_test_accessed':False,'includes_gradient_followup':True})
        if phase in ['all','train']:
            summaries=[self.train_arm(a) for a in self.dcfg['capacity']['arms']]
            sae=next(s for s in summaries if s['arm']['name']=='large_SAE_T')
            if sae['max_train_J']>=.75:
                for arm in self.dcfg['capacity']['conditional_extensions']['arms']:summaries.append(self.train_arm(arm))
            dump(self.out/'summary.json',{'arms':summaries,'extension_triggered':sae['max_train_J']>=.75,'formal_test_accessed':False})
        after=self.runner.weight_fingerprint();assert before==after,'Frozen model or SAE changed';dump(self.out/'frozen_after.json',{'sha256':after,'exact_match':True})
        log('Requested diagnostic phase complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--phase',default='all',choices=['all','diagnostics','train','followup','answer_followup','answer_direction','answer_sae']);a=p.parse_args();dcfg=yaml.safe_load(Path(a.config).read_text());Debug(dcfg,Path(a.out)).run(a.phase)
