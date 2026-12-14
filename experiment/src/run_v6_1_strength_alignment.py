"""Independent, fixed-budget V6.1 strength alignment experiment; train/dev only."""
from __future__ import annotations
import argparse,collections,copy,hashlib,math,os,platform,random,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch,yaml
from .v6_faithfulness_metrics import read,read_rows,dump,sha,summary
from .v6_faithfulness_model import Runner,log,save,tensor_sha
from .v6_1_update import update
OLD=Path('experiment/outputs/neurosep_v6_phase1/v6_20260911')
CONFIG=Path('experiment/configs/neurosep_v6_1_strength_alignment.yaml')
OUT=Path('experiment/outputs/neurosep_v6_1_strength_alignment/v6_1_20260913')
CS=['U','N','O','D1','D2']

def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def rng():return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state())
def restore(s):
    torch.set_rng_state(s['torch']);torch.cuda.set_rng_state(s['cuda']);random.setstate(s['python']);np.random.set_state(s['numpy'])

def reset(r,cfg):
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    init=torch.load(OLD/'initialization.pt',map_location='cpu',weights_only=False)
    with torch.no_grad():r.d.copy_(init['direction'].to(r.device))
    r.d.grad=None;r.beta=init['beta']
    return torch.optim.AdamW([r.d],lr=cfg['learning_rate'],betas=(.9,.999),eps=1e-8,weight_decay=0.)

def guard(out):
    for p,h in read(out/'protocol.json')['files'].items():assert sha(p)==h,(p,'registered file changed')

def register(cfg,out):
    if (out/'protocol.json').exists():guard(out);return
    tr=read_rows(OLD/'data/train.jsonl');dv=read_rows(OLD/'data/dev.jsonl')
    gids=list(dict.fromkeys(x['group_id'] for x in tr))[:64];probe=[x for x in tr if x['group_id'] in gids]
    dump(out/'probe_manifest.json',dict(group_ids=gids,sample_ids=[x['sample_id'] for x in probe],selection='first 64 groups in train first-appearance order'))
    assert read(OLD/'runs/B5/42/schedule.json')==read(OLD/'runs/B6/42/schedule.json')
    schedule=read(OLD/'runs/B5/42/schedule.json');assert len(schedule)==2000
    for b in schedule:assert {c:len(v) for c,v in b.items()}==dict(U=4,N=1,O=1,D1=1,D2=1)
    counts={}
    for split,rows in [('train',tr),('dev',dv)]:
        base={x['sample_id']:x for x in read_rows(OLD/f'baseline/{split}.jsonl')}
        assert set(base)=={x['sample_id'] for x in rows};assert set(x['condition'] for x in rows)==set(CS)
        counts[split]={c:dict(n=sum(x['condition']==c for x in rows),baseline_correct=sum(x['condition']==c and x['em'] for x in base.values()),q=sum(x['condition']==c and x['em'] and x['completed_normally'] for x in base.values())) for c in CS}
    assert [counts['train'][c]['q'] for c in CS[1:]]==[53,177,16,40]
    init=torch.load(OLD/'initialization.pt',map_location='cpu',weights_only=False)
    files=[CONFIG,Path('NeuroSep_V6_1_StrengthAlignment_Experiment_CodexCLI.md'),out/'probe_manifest.json',OLD/'initialization.pt',OLD/'runs/B5/42/schedule.json',OLD/'runs/B6/42/schedule.json']
    files += [OLD/f'{kind}/{split}.jsonl' for kind in ['data','baseline'] for split in ['train','dev']]
    files += list(Path('experiment/src').glob('*v6_1*.py'))+[Path('experiment/src/v6_faithfulness_model.py'),Path('experiment/src/v6_faithfulness_metrics.py')]
    # Verify original immutable implementation and permitted input files against V6 provenance.
    oldp=read(OLD/'protocol.json');olddata=read(OLD/'data_ready.json')['files']
    for p in files:
        expected=oldp.get('code_sha256',{}).get(str(p),olddata.get(str(p)))
        if expected:assert sha(p)==expected
    dump(out/'protocol.json',dict(config=cfg,files={str(p):sha(p) for p in files},counts=counts,beta=init['beta'],initial_direction_sha256=tensor_sha(init['direction']),model_fingerprint=read(OLD/'runtime_ready.json')['fingerprint'],model_environment=read(OLD/'environment.json'),primary=dict(step=2000,eval_multiplier=2),registered_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),seed=42,formal_updates=8000,temporary_updates=8,bootstrap_seed=20260913,bootstrap_reps=10000,selection=False,test_access=False))
    log('protocol registered')

def probe(r,rows,base,m,cfg,path,opt=None):
    if path.with_suffix('.json').exists():return read(path.with_suffix('.json'))
    state=rng();d=r.d.detach().clone();grad=None if r.d.grad is None else r.d.grad.clone();optstate=copy.deepcopy(opt.state_dict()) if opt else None
    began=time.monotonic();vectors={k:torch.zeros_like(r.d) for k in ['U','P','K']};parts={};ce_tokens=kl_tokens=0
    for c in CS:
        subset=[x for x in rows if x['condition']==c];assert subset
        weight=1. if c=='U' else .25;lc=lk=0.;kg=torch.zeros_like(r.d)
        for i in range(0,len(subset),cfg['microbatch']):
            sub=subset[i:i+cfg['microbatch']];loss=weight*r.ce(sub,multiplier=m).sum()/len(subset)
            vectors['U' if c=='U' else 'P']+=torch.autograd.grad(loss,r.d)[0].detach();lc+=float(loss.detach())
            ce_tokens+=sum(len(r.encode(x['prompt']))+len(r.target(x['answers'][0]))-1 for x in sub)
        eligible=[x for x in subset if base[x['sample_id']]['em'] and base[x['sample_id']]['completed_normally']] if c!='U' else []
        for i in range(0,len(eligible),cfg['microbatch']):
            sub=eligible[i:i+cfg['microbatch']];loss=.25*r.kl(sub,base,multiplier=m).sum()/len(subset)
            kg+=torch.autograd.grad(loss,r.d)[0].detach();lk+=float(loss.detach())
            kl_tokens+=2*sum(len(r.encode(x['prompt']))+len(base[x['sample_id']]['generated_token_ids'])-1 for x in sub)
        vectors['K']+=kg
        if c!='U':vectors['K_'+c]=kg
        parts[c]=dict(n=len(subset),q=len(eligible),weighted_ce=lc,weighted_kl=lk)
    vectors['CE']=vectors['U']+vectors['P'];tangent={k:g-d*torch.dot(d,g) for k,g in vectors.items()}
    raw={k:float(g.norm()) for k,g in vectors.items()};tan={k:float(g.norm()) for k,g in tangent.items()};tol=cfg['probe_near_zero']
    def cos(a,b):return float(torch.dot(tangent[a],tangent[b])/(tan[a]*tan[b])) if min(tan[a],tan[b])>tol else None
    assert equal(r.d,d) and equal(r.d.grad,grad) and equal(rng(),state)
    if opt:assert equal(opt.state_dict(),optstate)
    restore(state)
    result=dict(probe_multiplier=m,parts=parts,L_U=parts['U']['weighted_ce'],L_P=sum(parts[c]['weighted_ce'] for c in CS[1:]),L_K=sum(parts[c]['weighted_kl'] for c in CS[1:]),raw_norms=raw,tangent_norms=tan,rho=tan['K']/tan['CE'] if tan['CE']>tol else None,cos_K_CE=cos('K','CE'),cos_U_P=cos('U','P'),near_zero_threshold=tol,state_unchanged=True,seconds=time.monotonic()-began,ce_input_tokens=ce_tokens,kl_both_branches_input_tokens=kl_tokens)
    save(path.with_suffix('.pt'),dict(direction=d.cpu(),gradients={k:v.cpu() for k,v in vectors.items()},tangent_gradients={k:v.cpu() for k,v in tangent.items()}));dump(path.with_suffix('.json'),result)
    log(f'probe m={m} rho={result["rho"]} seconds={result["seconds"]:.1f}');return result

def data(out):
    tr=read_rows(OLD/'data/train.jsonl');dv=read_rows(OLD/'data/dev.jsonl');base={x['sample_id']:x for x in read_rows(OLD/'baseline/train.jsonl')}
    ids=set(read(out/'probe_manifest.json')['sample_ids']);return tr,dv,base,[x for x in tr if x['sample_id'] in ids]

def identity(r,dv,out):
    part=[x for c in CS[:3] for x in dv if x['condition']==c][:0]
    part=[x for c in CS[:3] for x in [y for y in dv if y['condition']==c][:8]]
    a=r.generate(part,out/'no_hook.jsonl',None);b=r.generate(part,out/'m0.jsonl',0.)
    old={x['sample_id']:x for x in read_rows(OLD/'baseline/dev.jsonl')}
    assert all(x['generated_token_ids']==y['generated_token_ids']==old[x['sample_id']]['generated_token_ids'] for x,y in zip(a,b))
    return dict(n=len(a),no_hook_m0_baseline_matches=len(a),status='PASS')

def precheck(r,cfg,out):
    guard(out)
    if (out/'precheck/complete.json').exists():return
    tr,dv,base,pr=data(out);folder=out/'precheck';reset(r,cfg);fp=r.fingerprint();assert fp==read(out/'protocol.json')['model_fingerprint']
    u=[x for x in tr if x['condition']=='U'][:8];ys=[r.target(x['answers'][0]) for x in u]
    pred,ge=r.generate_batch(u,0.,audit=True)
    with torch.no_grad():_,te=r.forward_answers(u,ys,0.,audit=True)
    assert [sum(v) for v in ge[0]['mask']]==[1]*8
    assert [sum(v) for v in te[0]['mask']]==list(map(len,ys))
    for event in ge[1:]:assert [bool(v[0]) for v in event['mask']]==[event['call']<=len(p['generated_token_ids']) for p in pred]
    # Capture the identical upstream block output and actual hook additions in BF16.
    captures=[]
    def capture(mod,args,value):captures.append((value[0] if isinstance(value,tuple) else value).detach().clone())
    handle=r.module.register_forward_hook(capture)
    with torch.no_grad():r.forward_answers(u,ys,0.)
    handle.remove();h=captures[0];mask=r.pack(u,ys)[3]
    original=r.module;r.module=torch.nn.Identity()
    with torch.no_grad():
        with r.intervene(1,mask=mask):h1=r.module(h)
        with r.intervene(2,mask=mask):h2=r.module(h)
    r.module=original;err=(h2.float()-h.float())-2*(h1.float()-h.float());delta1=(r.beta*r.d).to(h.dtype);delta2=(2*r.beta*r.d).to(h.dtype)
    numerical=dict(dtype=str(h.dtype),cast_delta_doubling_max_abs=float((delta2-2*delta1).abs().max()),actual_added_delta_doubling_max_abs=float(err.abs().max()),actual_added_delta_doubling_rms=float(err.square().mean().sqrt()),explanation='BF16 addition to h rounds independently; cast delta should double exactly')
    assert numerical['cast_delta_doubling_max_abs']==0
    dump(folder/'mask_strength.json',dict(generation=ge,teacher=te,numerical=numerical,status='PASS'))
    del h,h1,h2,captures
    n=[x for x in tr if x['condition']=='N'][:8];calls=[];original_forward=r.forward_answers
    def tracked(rows,ys,multiplier=1.,audit=False):
        calls.append(dict(multiplier=multiplier,ids=[x['sample_id'] for x in rows],ys=ys));return original_forward(rows,ys,multiplier,audit)
    r.forward_answers=tracked
    zeros=r.kl(n,base,multiplier=0.);assert float(zeros.abs().max())<1e-7
    kls={}
    for m in [1,2]:
        z=r.kl(n,base,multiplier=m);g=torch.autograd.grad(z.mean(),r.d)[0];assert torch.isfinite(z).all() and torch.isfinite(g).all();kls[m]=dict(mean=float(z.mean().detach()),gradient_norm=float(g.norm()))
    r.forward_answers=original_forward
    assert [x['multiplier'] for x in calls]==[0.,0.,0.,1,0.,2]
    assert all(calls[i]['ys']==calls[i+1]['ys'] for i in range(0,6,2))
    dump(folder/'kl.json',dict(zero_max_abs=float(zeros.abs().max()),controlled=kls,calls=calls,status='PASS'))
    batch=read(OLD/'runs/B5/42/schedule.json')[0];byid={x['sample_id']:x for x in tr};checks={}
    for method,condition in cfg['conditions'].items():
        c=cfg|condition;opt=reset(r,c);a=update(r,opt,batch,byid,base,method,1,c,2000);expected=copy.deepcopy(dict(direction=r.d.detach(),optimizer=opt.state_dict(),rng=rng()))
        opt=reset(r,c)
        for m in [1,2]:probe(r,pr,base,m,c,folder/f'{method}_probe_m{m}',opt)
        b=update(r,opt,batch,byid,base,method,1,c,2000)
        actual=dict(direction=r.d.detach(),optimizer=opt.state_dict(),rng=rng());assert equal(expected,actual),method
        checks[method]=dict(first_update=a,after_probe_update=b,direction_optimizer_rng_identical=True)
        log(f'precheck {method} PASS')
    assert r.fingerprint()==fp
    dump(folder/'complete.json',dict(status='PASS',temporary_optimizer_updates=8,conditions=checks,identity=identity(r,dv,folder/'identity'),fingerprint=fp))

def train(r,cfg,out,method):
    guard(out);assert read(out/'precheck/complete.json')['status']=='PASS'
    folder=out/'runs'/method/'42';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    c=cfg|cfg['conditions'][method];tr,dv,base,pr=data(out);byid={x['sample_id']:x for x in tr};opt=reset(r,c)
    batches=read(OLD/'runs/B5/42/schedule.json');dump(folder/'schedule.json',batches)
    fp=r.fingerprint();assert fp==read(out/'protocol.json')['model_fingerprint'];history=[];start=0;began=time.monotonic()
    if (folder/'resume.pt').exists():
        cp=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False);assert cp['protocol_sha256']==sha(out/'protocol.json')
        with torch.no_grad():r.d.copy_(cp['direction'].to(r.device))
        opt.load_state_dict(cp['optimizer']);restore(cp['rng']);history=cp['history'];start=cp['step']
    def checkpoint(step,name):save(folder/name,dict(step=step,direction=r.d.detach().cpu(),beta=r.beta,optimizer=opt.state_dict(),rng=rng(),history=history,train_multiplier=c['train_multiplier'],lambda_kl=c['lambda_kl'],protocol_sha256=sha(out/'protocol.json'),schedule_sha256=sha(folder/'schedule.json')))
    def evaluate(step):
        checkpoint(step,f'checkpoint_step{step}.pt');oldrng=rng();evaluations=[]
        for m in [1,2]:
            pred=r.generate(dv,folder/f'dev_step{step}_m{m}.jsonl',m);metrics=summary(read_rows(OLD/'baseline/dev.jsonl'),pred)
            bdev={x['sample_id']:x for x in read_rows(OLD/'baseline/dev.jsonl')}
            for k in CS:metrics[k]['F']=sum(x['normalized_answer']!=bdev[x['sample_id']]['normalized_answer'] for x in pred if x['condition']==k)/metrics[k]['n']
            metrics['H_macro']=float(np.mean([metrics[k]['H'] for k in CS[1:]]))
            probe(r,pr,base,m,c,folder/f'probe_step{step}_m{m}',opt)
            cp=torch.load(folder/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
            with torch.no_grad():r.d.copy_(cp['direction'].to(r.device))
            lookup={x['sample_id']:x for x in pred};reloadn=0
            for k in CS[:3]:
                part=[x for x in dv if x['condition']==k][:8];again,_=r.generate_batch(part,m)
                assert all(x['generated_token_ids']==lookup[x['sample_id']]['generated_token_ids'] and x['padded_prompt_length']==lookup[x['sample_id']]['padded_prompt_length'] for x in again);reloadn+=len(again)
            reproduction=None
            if method in ['A','B'] and step:
                oldfolder=OLD/'runs'/('B5' if method=='A' else 'B6')/'42';oldpred=read_rows(oldfolder/f'dev_step{step}_m{m}.jsonl');oldmap={x['sample_id']:x for x in oldpred};oldcp=torch.load(oldfolder/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
                reproduction=dict(n=len(pred),token_matches=sum(x['generated_token_ids']==oldmap[x['sample_id']]['generated_token_ids'] for x in pred),input_boundary_matches=sum(x['prompt_token_ids']==oldmap[x['sample_id']]['prompt_token_ids'] and x['padded_prompt_length']==oldmap[x['sample_id']]['padded_prompt_length'] for x in pred),direction_exact=equal(cp['direction'],oldcp['direction']),direction_l2=float((cp['direction']-oldcp['direction']).norm()))
            evaluations.append(dict(method=method,step=step,train_multiplier=c['train_multiplier'],eval_multiplier=m,metrics=metrics,reload_matches=reloadn,reproduction=reproduction,generation_prompt_tokens=sum(x['prompt_tokens'] for x in pred),generation_answer_tokens=sum(len(x['generated_token_ids']) for x in pred)))
        assert equal(rng(),oldrng);dump(folder/f'evaluation_step{step}.json',evaluations)
    torch.cuda.reset_peak_memory_stats();log(f'{method} formal start={start} train_multiplier={c["train_multiplier"]}')
    if start in cfg['save_steps']:evaluate(start)
    for step in range(start+1,2001):
        history.append(update(r,opt,batches[step-1],byid,base,method,step,c,2000))
        if step%25==0:log(f'{method} step={step}/2000 loss={history[-1]["loss"]:.6f}')
        if step%100==0:checkpoint(step,'resume.pt');dump(folder/'history.json',history)
        if step in cfg['save_steps']:evaluate(step)
    assert r.fingerprint()==fp and int(opt.state[r.d]['step'])==2000
    exposures=collections.Counter(x for b in batches for ids in b.values() for x in ids)
    dump(folder/'complete.json',dict(status='COMPLETE',method=method,steps=2000,adam_step=2000,train_multiplier=c['train_multiplier'],lambda_kl=c['lambda_kl'],model_fingerprint_before=fp,model_fingerprint_after=fp,identity=identity(r,dv,folder/'identity'),elapsed_seconds=time.monotonic()-began,training_seconds=sum(h['seconds'] for h in history),ce_input_tokens=sum(h['ce_input_tokens'] for h in history),kl_both_branches_input_tokens=sum(h['kl_both_branches_input_tokens'] for h in history),peak_gpu_bytes=torch.cuda.max_memory_allocated(),physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],exposures=dict(exposures),formal_updates=len(history)))
    log(f'{method} complete')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['register','precheck','train','all'],default='all');ap.add_argument('--method',choices=['A','B','C','D']);ap.add_argument('--out',default=str(OUT));a=ap.parse_args();out=Path(a.out);cfg=yaml.safe_load(CONFIG.read_text())
    if a.phase=='register':register(cfg,out);return
    if a.phase=='all':
        register(cfg,out);began=time.monotonic();env=os.environ.copy();env['CUBLAS_WORKSPACE_CONFIG']=':4096:8';env['PYTHONPATH']='experiment/cache/v6/report_deps:experiment/cache/v6/python_deps:.'
        def launch(phase,gpu,method=None):
            e=env|{'CUDA_VISIBLE_DEVICES':str(gpu)};f=open(out/f'{phase}_{method or "precheck"}_gpu{gpu}.log','a');cmd=[sys.executable,'-u','-m','experiment.src.run_v6_1_strength_alignment','--phase',phase,'--out',str(out)]+(['--method',method] if method else [])
            return subprocess.Popen(cmd,env=e,stdout=f,stderr=subprocess.STDOUT),f
        p,f=launch('precheck',6);code=p.wait();f.close();assert code==0,'precheck failed'
        jobs=[launch('train',6,'A'),launch('train',7,'B'),launch('train',6,'C'),launch('train',7,'D')]
        codes=[p.wait() for p,f in jobs]
        for p,f in jobs:f.close()
        assert codes==[0]*4,('formal jobs failed',codes)
        dump(out/'execution.json',dict(wall_seconds=time.monotonic()-began,codes=codes,gpu_assignment={'A':6,'B':7,'C':6,'D':7},shared_gpu=True))
        subprocess.run([sys.executable,'-m','experiment.scripts.report_v6_1_strength_alignment','--out',str(out)],env=env,check=True);return
    r=Runner(cfg)
    if a.phase=='precheck':precheck(r,cfg,out)
    else:train(r,cfg,out,a.method)
if __name__=='__main__':main()
