"""V6 execution stages. Physical GPU use is restricted to 6 and 7."""
from __future__ import annotations
import argparse,collections,copy,math,os,platform,random,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch,yaml
from .v6_faithfulness_metrics import METHODS,NAMES,read,dump,read_rows,sha,summary,select_candidates
from .v6_faithfulness_model import Runner,log,save,tensor_sha

DEFAULT_OUT='experiment/outputs/neurosep_v6_phase1/v6_20260911'
CONFIG='experiment/configs/neurosep_v6_phase1_faithfulness.yaml'

def check_inputs(out):
    for path,h in read(out/'data_ready.json')['files'].items():assert sha(path)==h,(path,'data modified')
    if (out/'protocol.json').exists():
        p=read(out/'protocol.json')
        assert sha(CONFIG)==p['config_sha256'],'config changed after registration'
        for path,h in p['code_sha256'].items():assert sha(path)==h,(path,'code changed after registration')

def initialize_direction(r,out,method,seed):
    state=torch.load(out/'initialization.pt',map_location='cpu',weights_only=False)
    if method=='B7':d=torch.randn(len(r.d),generator=torch.Generator().manual_seed(seed));d/=d.norm()
    else:d=state['direction']
    with torch.no_grad():r.d.copy_(d.to(r.device))
    r.beta=state['beta'];r.d.grad=None

def relevant(method):return ['U','N','O','D1','D2'] if method in ['B5','B6'] else ['U','N','O']

def schedule(rows,method,seed,steps):
    pools={c:[x for x in rows if x['condition']==c] for c in relevant(method)}
    counts={'U':4} if method=='B2' else {'U':4,'N':1,'O':1,'D1':1,'D2':1} if method in ['B5','B6'] else {'U':4,'N':2,'O':2}
    rngs={c:random.Random(seed*100+['U','N','O','D1','D2'].index(c)) for c in counts}
    orders={c:[] for c in counts};cursors={c:0 for c in counts};batches=[]
    for step in range(steps):
        batch={}
        for c,n in counts.items():
            if not pools[c]:raise RuntimeError(f'No training rows for {c}')
            ids=[]
            while len(ids)<n:
                if cursors[c]>=len(orders[c]):orders[c]=list(range(len(pools[c])));rngs[c].shuffle(orders[c]);cursors[c]=0
                ids.append(pools[c][orders[c][cursors[c]]]['sample_id']);cursors[c]+=1
            batch[c]=ids
        batches.append(batch)
    return batches

def update(r,optimizer,batch,byid,baseline,method,step,cfg,total_steps):
    lr=cfg['final_learning_rate']+.5*(cfg['learning_rate']-cfg['final_learning_rate'])*(1+math.cos(math.pi*(step-1)/max(1,total_steps-1)))
    for g in optimizer.param_groups:g['lr']=lr
    optimizer.zero_grad(set_to_none=True);before=r.d.detach().clone();parts={};tokens=0;started=time.monotonic()
    protection=len(batch)-1
    for c,ids in batch.items():
        rows=[byid[x] for x in ids];weight=1. if c=='U' else 1/protection
        ce_total=0.;kl_total=0.
        for start in range(0,len(rows),cfg['microbatch']):
            sub=rows[start:start+cfg['microbatch']];ce=r.ce(sub);loss=weight*ce.sum()/len(rows);loss.backward()
            ce_total+=float(ce.detach().sum())/len(rows)
            tokens+=sum(len(r.encode(x['prompt']))+len(r.target(x['answers'][0]))-1 for x in sub)
        if method in ['B4','B6','B7'] and c!='U':
            correct=[x for x in rows if baseline[x['sample_id']]['em'] and baseline[x['sample_id']]['completed_normally']]
            for start in range(0,len(correct),cfg['microbatch']):
                sub=correct[start:start+cfg['microbatch']];kl=r.kl(sub,baseline)
                (cfg['lambda_kl']*weight*kl.sum()/len(rows)).backward();kl_total+=float(kl.detach().sum())/len(rows)
        parts[c]={'ce':ce_total,'kl':kl_total,'weight':weight}
    grad=float(torch.nn.utils.clip_grad_norm_([r.d],1.));assert math.isfinite(grad)
    optimizer.step()
    with torch.no_grad():r.d.div_(r.d.norm())
    assert torch.isfinite(r.d).all() and all(p.grad is None and not p.requires_grad for p in r.model.parameters())
    return dict(step=step,learning_rate=lr,loss=sum(v['weight']*(v['ce']+cfg['lambda_kl']*v['kl']) for v in parts.values()),terms=parts,gradient_norm=grad,
        update_norm=float((r.d-before).norm()),direction_norm=float(r.d.norm()),adam_step=int(optimizer.state[r.d]['step']),ce_input_tokens=tokens,seconds=time.monotonic()-started)

def identity(r,rows,folder,baseline=None):
    # Compare full fixed batches, never regroup the baseline inside a condition.
    part=[]
    for c in ['U','N','O']:
        part.extend([x for x in rows if x['condition']==c][:32])
    p=r.generate(part,folder/'no_hook.jsonl',None);q=r.generate(part,folder/'u0.jsonl',0.)
    assert all(x['generated_token_ids']==y['generated_token_ids'] for x,y in zip(p,q))
    matches=None
    if baseline is not None:
        original={x['sample_id']:x for x in baseline}
        matches=sum(x['generated_token_ids']==original[x['sample_id']]['generated_token_ids'] for x in p)
        assert matches==len(p),'Uncontrolled replay differs from frozen global baseline'
    dump(folder/'audit.json',dict(n=len(p),exact_matches=len(p),global_baseline_matches=matches,status='PASS'))

def prepare_runtime(r,cfg,out):
    check_inputs(out)
    if (out/'runtime_ready.json').exists():return
    # Validate all inputs before any model evaluations, including sealed test inputs.
    lengths={}
    for split in ['train','dev','test','general']:
        rows=read_rows(out/'data'/f'{split}.jsonl');lens=[len(r.encode(x['prompt'])) for x in rows];lengths[split]=dict(n=len(lens),max=max(lens),mean=float(np.mean(lens)))
    dump(out/'tokenization_audit.json',dict(lengths=lengths,chat_template_sha256=__import__('hashlib').sha256(r.tokenizer.chat_template.encode()).hexdigest(),eos_ids=r.eos,train_terminal_id=r.end_id,explicit_position_ids=True))
    fp=r.fingerprint();model_files={str(p):sha(p) for p in Path(cfg['model']['path']).glob('*') if p.is_file() and p.suffix in ['.json','.model','.safetensors']}
    dump(out/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,transformers=__import__('transformers').__version__,datasets=__import__('datasets').__version__,gpu=torch.cuda.get_device_name(),allowed_gpus=[6,7],model_files=model_files,model_fingerprint=fp))
    code={str(p):sha(p) for pattern in ['experiment/src/*v6*.py','experiment/scripts/*v6*.py','experiment/tests/test_v6*.py'] for p in Path('.').glob(pattern)}
    dump(out/'protocol.json',dict(version=cfg['version'],config=cfg,config_sha256=sha(CONFIG),code_sha256=code,plan_sha256=sha('NeuroSep_V6_Phase1_Faithfulness_Experiment_CodexCLI.md'),
        data_manifest_sha256=sha(out/'data_ready.json'),model_identity='google/gemma-2-2b-it',actual_group_counts={s:len({x['group_id'] for x in read_rows(out/'data'/f'{s}.jsonl')}) for s in ['train','dev','test']},
        amendments_before_model_evaluation=['test reduced to available independent question clusters before evaluation','missing distractor families retained as missing; actual denominators reported','automated data quality checks; no human review claimed','HTML stripped consistently from original and updated passages; 750-word source cutoff before splitting'],
        primary_comparisons=[['B4','B3'],['B6','B5']],paper_repository_commit='143e9a8454ff440a876d9e12dce9c1c91e51e6c9',test_opened=False))
    tr=read_rows(out/'data'/'train.jsonl');dev=read_rows(out/'data'/'dev.jsonl')
    r.generate(tr,out/'baseline'/'train.jsonl',None);r.generate(dev,out/'baseline'/'dev.jsonl',None)
    init=r.initialize([x for x in tr if x['condition']=='U'],out/'initialization.pt')
    dump(out/'initialization.json',{k:v for k,v in init.items() if k!='direction'}|{'direction_sha256':tensor_sha(init['direction'])})
    identity(r,tr,out/'identity'/'train',read_rows(out/'baseline'/'train.jsonl'));identity(r,dev,out/'identity'/'dev',read_rows(out/'baseline'/'dev.jsonl'))
    audit_rows=[x for x in tr if x['condition']=='U'][:8]
    pred,gen_events=r.generate_batch(audit_rows,0.,audit=True)
    ys=[r.target(x['answers'][0]) for x in audit_rows]
    with torch.no_grad():_,teacher_events=r.forward_answers(audit_rows,ys,0.,audit=True)
    assert [sum(v) for v in gen_events[0]['mask']]==[1]*len(audit_rows)
    assert [sum(v) for v in teacher_events[0]['mask']]==[len(y) for y in ys]
    dump(out/'position_audit.json',dict(sample_ids=[x['sample_id'] for x in audit_rows],generation=gen_events,teacher=teacher_events,target_lengths=[len(y) for y in ys],status='PASS'))
    base=read_rows(out/'baseline'/'train.jsonl');q={c:dict(n=sum(x['condition']==c for x in base),correct_completed=sum(x['condition']==c and x['em'] and x['completed_normally'] for x in base)) for c in ['N','O','D1','D2']}
    dump(out/'runtime_ready.json',dict(status='READY',fingerprint=fp,q=q));log('Runtime preparation complete')

def train_one(r,cfg,out,method,seed,precheck=False):
    check_inputs(out);folder=out/('precheck' if precheck else 'runs')/method/str(seed);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():log(f'skip completed {folder}');return
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);initialize_direction(r,out,method,seed)
    train=read_rows(out/'data'/'train.jsonl');dev=[x for x in read_rows(out/'data'/'dev.jsonl') if x['condition'] in relevant(method)]
    if precheck:
        gids=list(dict.fromkeys(x['group_id'] for x in train))[:32];train=[x for x in train if x['group_id'] in gids]
    steps=100 if precheck else cfg['steps'];batches=schedule(train,method,seed,steps);byid={x['sample_id']:x for x in train}
    base={x['sample_id']:x for x in read_rows(out/'baseline'/'train.jsonl')};devbase=read_rows(out/'baseline'/'dev.jsonl')
    dump(folder/'schedule.json',batches)
    opt=torch.optim.AdamW([r.d],lr=cfg['learning_rate'],betas=(.9,.999),eps=1e-8,weight_decay=0.)
    fp=r.fingerprint();assert fp==read(out/'runtime_ready.json')['fingerprint'];initial=tensor_sha(r.d)
    history=[];start=0;resumep=folder/'resume.pt'
    if resumep.exists():
        cp=torch.load(resumep,map_location='cpu',weights_only=False);assert cp['protocol_sha256']==sha(out/'protocol.json');assert cp['schedule_sha256']==sha(folder/'schedule.json')
        with torch.no_grad():r.d.copy_(cp['direction'].to(r.device))
        opt.load_state_dict(cp['optimizer']);start=cp['step'];history=cp['history'];torch.set_rng_state(cp['torch_rng']);torch.cuda.set_rng_state(cp['cuda_rng']);random.setstate(cp['python_rng']);np.random.set_state(cp['numpy_rng'])
    def checkpoint(step,name):
        save(folder/name,dict(step=step,direction=r.d.detach().cpu(),optimizer=opt.state_dict(),history=history,beta=r.beta,initial_direction_sha256=initial,
            protocol_sha256=sha(out/'protocol.json'),schedule_sha256=sha(folder/'schedule.json'),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state()))
    def evaluate(step):
        metrics=[]
        for mult in cfg['multipliers']:
            path=folder/f'dev_step{step}_m{mult:g}.jsonl';pred=r.generate(dev,path,mult)
            metrics.append(dict(method=method,seed=seed,step=step,multiplier=mult,checkpoint=str(folder/f'checkpoint_step{step}.pt'),metrics=summary(devbase,pred)))
        dump(folder/f'evaluation_step{step}.json',metrics)
    began=time.monotonic();torch.cuda.reset_peak_memory_stats();log(f'train {method} seed={seed} start={start} total={steps} precheck={precheck}')
    if not precheck and start in cfg['save_steps']:evaluate(start)
    for step in range(start+1,steps+1):
        history.append(update(r,opt,batches[step-1],byid,base,method,step,cfg,steps))
        if step%25==0:
            log(f'{method}/{seed} step={step}/{steps} loss={history[-1]["loss"]:.5f} grad={history[-1]["gradient_norm"]:.4f}')
        if step%100==0:checkpoint(step,'resume.pt');dump(folder/'history.json',history)
        if not precheck and step in cfg['save_steps']:
            checkpoint(step,f'checkpoint_step{step}.pt');evaluate(step)
    after=r.fingerprint();assert after==fp
    assert int(opt.state[r.d]['step'])==steps
    counts=collections.Counter(x for b in batches for ids in b.values() for x in ids)
    if not precheck:
        # Reload exact checkpoint on the same fixed first U batch.
        last=cfg['save_steps'][-1];cp=torch.load(folder/f'checkpoint_step{last}.pt',map_location='cpu',weights_only=False)
        with torch.no_grad():r.d.copy_(cp['direction'].to(r.device))
        saved=read_rows(folder/f'dev_step{last}_m1.jsonl');part=[x for x in dev if x['condition']=='U'][:8]
        replay,_=r.generate_batch(part,1.);lookup={x['sample_id']:x for x in saved}
        assert all(x['generated_token_ids']==lookup[x['sample_id']]['generated_token_ids'] for x in replay)
        identity(r,dev,folder/'identity',devbase)
    dump(folder/'complete.json',dict(method=method,seed=seed,steps=steps,precheck=precheck,model_fingerprint_before=fp,model_fingerprint_after=after,frozen=True,
        initial_direction_sha256=initial,final_direction_sha256=tensor_sha(r.d),elapsed_seconds=time.monotonic()-began,train_seconds=sum(h['seconds'] for h in history),peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        total_exposures=sum(counts.values()),exposures=dict(counts),trainable_parameters=r.d.numel(),adam_step=int(opt.state[r.d]['step'])))

def select_all(cfg,out):
    check_inputs(out);path=out/'selected_configs.json'
    if path.exists():return
    selections={}
    for method in METHODS:
        for seed in cfg['seeds']:
            folder=out/'runs'/method/str(seed);assert read(folder/'complete.json')['steps']==cfg['steps']
            candidates=[c for step in cfg['save_steps'] for c in read(folder/f'evaluation_step{step}.json')]
            selections[f'{method}/{seed}']=select_candidates(candidates,[c for c in relevant(method) if c!='U'])
    diffmean=read(out/'diffmean_dev.json')
    if isinstance(diffmean,list):selections['B1']=select_candidates(diffmean,['N','O'])
    dump(path,dict(selections=selections,locked_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),test_opened=False,protocol_sha256=sha(out/'protocol.json')))
    dump(out/'selection_lock.json',{'sha256':sha(path),'checkpoint_sha256':{c['checkpoint']:sha(c['checkpoint']) for s in selections.values() for c in [s['operating'],s['matched']] if c is not None}})
    log('Selections frozen; test may now be opened')

def test_jobs(out):
    selected=read(out/'selected_configs.json');jobs=[]
    for key,s in selected['selections'].items():
        seen=set()
        for role in ['operating','matched']:
            c=s[role]
            if c is None:continue
            signature=(c['checkpoint'],c['multiplier'])
            if signature in seen:continue
            seen.add(signature);jobs.append(dict(key=key,role=role,**c))
    return jobs

def test_worker(r,cfg,out,worker):
    check_inputs(out);lock=read(out/'selection_lock.json');assert sha(out/'selected_configs.json')==lock['sha256']
    for p,h in lock['checkpoint_sha256'].items():assert sha(p)==h
    test=read_rows(out/'data'/'test.jsonl');gen=read_rows(out/'data'/'general.jsonl');fp=r.fingerprint()
    assert fp==read(out/'runtime_ready.json')['fingerprint']
    for index,job in enumerate(test_jobs(out)):
        if index%2!=worker:continue
        initialize_direction(r,out,job['method'],job['seed'])
        cp=torch.load(job['checkpoint'],map_location='cpu',weights_only=False)
        with torch.no_grad():r.d.copy_(cp['direction'].to(r.device))
        r.beta=cp['beta'];folder=out/'test'/job['key']/f'step{job["step"]}_m{job["multiplier"]:g}'
        r.generate(test,folder/'predictions.jsonl',job['multiplier']);r.generate(gen,folder/'general.jsonl',job['multiplier'])
        part=[x for x in test if x['condition']=='U'][:32];identity(r,part,folder/'identity',read_rows(out/'baseline'/'test.jsonl'))
        # Repeat the first saved batch after a fresh reload; saved above, no selection.
        with torch.no_grad():r.d.copy_(cp['direction'].to(r.device))
        saved={x['sample_id']:x for x in read_rows(folder/'predictions.jsonl')};again,_=r.generate_batch(part[:8],job['multiplier'])
        assert all(x['generated_token_ids']==saved[x['sample_id']]['generated_token_ids'] for x in again)
        dump(folder/'complete.json',dict(job=job,n_test=len(test),n_general=len(gen),reload_matches=len(again),selection_sha256=lock['sha256'],direction_sha256=tensor_sha(r.d)))
    assert r.fingerprint()==fp;dump(out/f'test_worker{worker}_complete.json',dict(status='COMPLETE',fingerprint=fp))

def orchestration(cfg,out):
    """One coordinator; separate processes restrict each worker to one allowed GPU."""
    out.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['CUBLAS_WORKSPACE_CONFIG']=':4096:8';env['PYTHONPATH']=str(Path('experiment/cache/v6/python_deps').resolve())+os.pathsep+str(Path('.').resolve())
    def start(phase,gpu,worker=0):
        e=env.copy();e['CUDA_VISIBLE_DEVICES']=str(gpu)
        f=open(out/f'{phase}_gpu{gpu}.log','a')
        p=subprocess.Popen([sys.executable,'-u','-m','experiment.src.run_v6_faithfulness','--phase',phase,'--out',str(out),'--worker',str(worker)],env=e,stdout=f,stderr=subprocess.STDOUT)
        return p,f
    def wait_all(ps):
        codes=[p.wait() for p,f in ps]
        for p,f in ps:f.close()
        if any(codes):raise RuntimeError(f'Execution stage failed; inspect logs (exit codes {codes})')
    wait_all([start('prepare',6)])
    wait_all([start('precheck',6)])
    wait_all([start('train',6,0),start('train',7,1)])
    select_all(cfg,out)
    wait_all([start('baseline-test',6)])
    wait_all([start('test',6,0),start('test',7,1)])
    for mod in ['experiment.scripts.report_v6_faithfulness','experiment.scripts.audit_v6_faithfulness']:
        subprocess.run([sys.executable,'-m',mod,'--out',str(out)],env=env,check=True)
    log('All registered experiment stages complete')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['all','prepare','precheck','train','select','baseline-test','test'],required=True);ap.add_argument('--worker',type=int,choices=[0,1],default=0);ap.add_argument('--out',default=DEFAULT_OUT);a=ap.parse_args()
    cfg=yaml.safe_load(Path(CONFIG).read_text());out=Path(a.out)
    if a.phase=='all':orchestration(cfg,out);return
    if a.phase=='select':select_all(cfg,out);return
    r=Runner(cfg)
    if a.phase=='prepare':
        prepare_runtime(r,cfg,out);initialize_direction(r,out,'B1',42)
        if not (out/'diffmean_dev.json').exists():
            state=torch.load(out/'initialization.pt',map_location='cpu',weights_only=False)
            if state['diffmean_fallback']:
                dump(out/'diffmean_dev.json',dict(available=False,reason='degenerate mean contrast'))
                return
            dev=[x for x in read_rows(out/'data'/'dev.jsonl') if x['condition'] in ['U','N','O']];base=read_rows(out/'baseline'/'dev.jsonl');candidates=[]
            for m in cfg['multipliers']:
                pred=r.generate(dev,out/'diffmean'/f'dev_m{m:g}.jsonl',m)
                candidates.append(dict(method='B1',seed=42,step=0,multiplier=m,checkpoint=str(out/'initialization.pt'),metrics=summary(base,pred)))
            dump(out/'diffmean_dev.json',candidates)
    elif a.phase=='precheck':
        for method in ['B3','B4']:train_one(r,cfg,out,method,42,True)
    elif a.phase=='train':
        jobs=[(m,s) for m in METHODS for s in cfg['seeds']]
        for index,(method,seed) in enumerate(jobs):
            if index%2==a.worker:train_one(r,cfg,out,method,seed)
        dump(out/f'train_worker{a.worker}_complete.json',{'status':'COMPLETE'})
    elif a.phase=='baseline-test':
        check_inputs(out);assert sha(out/'selected_configs.json')==read(out/'selection_lock.json')['sha256']
        dump(out/'test_opening.json',dict(selection_sha256=sha(out/'selected_configs.json'),opened_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        initialize_direction(r,out,'B1',42)
        for split in ['test','general']:r.generate(read_rows(out/'data'/f'{split}.jsonl'),out/'baseline'/f'{split}.jsonl',None)
    elif a.phase=='test':test_worker(r,cfg,out,a.worker)

if __name__=='__main__':main()
