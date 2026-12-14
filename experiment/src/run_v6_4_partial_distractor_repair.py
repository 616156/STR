"""V6.4 distractor supervision: fixed train-pool diagnosis and dev observations."""
from __future__ import annotations
import argparse,collections,copy,math,os,platform,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch,yaml
from .v6_faithfulness_metrics import read,read_rows,dump,sha,summary
from .v6_faithfulness_model import log,save,tensor_sha
from .run_v6_1_strength_alignment import OLD,rng,restore,equal,reset,guard,data,CS
from .v6_2_runner import CostRunner
from .v6_4_update import update
from .v6_4_probe import probe
from .v6_4_weights import coefficient,ETAS
PREV=Path('experiment/outputs/neurosep_v6_3_distractor_supervision/v6_3_20260913')
CONFIG=Path('experiment/configs/neurosep_v6_4_partial_distractor_repair.yaml')
OUT=Path('experiment/outputs/neurosep_v6_4_partial_distractor_repair/v6_4_20260913')
METHODS=['E0','E025','E05','E1']
ENDPOINTS={'E0':'S0','E1':'R'}

def register(cfg,out):
    if (out/'protocol.json').exists():guard(out);return
    assert cfg['methods']==METHODS
    assert all(cfg['conditions'][m]['d_repair_weight']==ETAS[m] and cfg['conditions'][m]['train_multiplier']==2 and cfg['conditions'][m]['lambda_kl']==1 for m in METHODS)
    train=read_rows(OLD/'data/train.jsonl');base={x['sample_id']:x for x in read_rows(OLD/'baseline/train.jsonl')};schedule=read(OLD/'runs/B5/42/schedule.json')
    assert schedule==read(OLD/'runs/B6/42/schedule.json') and len(schedule)==2000
    for batch in schedule:assert {c:len(v) for c,v in batch.items()}==dict(U=4,N=1,O=1,D1=1,D2=1)
    byid={x['sample_id']:x for x in train};masks={sid:dict(r=bool(b['em']),q=bool(b['em'] and b['completed_normally']),completed_normally=b['completed_normally'],condition=byid[sid]['condition']) for sid,b in base.items()}
    assert not any(v['r'] and not v['q'] for v in masks.values())
    pg={c:sum(masks[sid]['r'] for b in schedule for sid in b[c])/2000 for c in CS[1:]};assert pg==cfg['expected_schedule_weights']
    for v in masks.values():v['ce_weights']={m:coefficient(m,v['condition'],v['r'],pg) for m in METHODS}
    totals={}
    for c in CS:
        ids=[sid for b in schedule for sid in b[c]]
        totals[c]=dict(presented=len(ids),r_exposures=sum(masks[sid]['r'] for sid in ids),p_g=pg.get(c),coefficients={m:sum(masks[sid]['ce_weights'][m] for sid in ids) for m in METHODS})
    for c,n in [('D1',240),('D2',478)]:
        assert totals[c]['r_exposures']==n
        for m,eta in ETAS.items():assert totals[c]['coefficients'][m]==n+(2000-n)*eta
    for m,total in zip(METHODS,[10515,11335.5,12156,13797]):assert sum(totals[c]['coefficients'][m] for c in CS)==total
    assert all(len({v['ce_weights'][m] for m in METHODS})==1 for v in masks.values() if v['condition'] in ['U','N','O'])
    dump(out/'masks_weights.json',dict(samples=masks,schedule_counts=totals,schedule_weights=pg,d_repair_weights=ETAS,r_definition='strict frozen baseline EM',q_definition='r AND completed_normally',strict_correct_abnormal_count=0))
    probe_manifest=read(PREV/'probe_manifest.json');gids=list(dict.fromkeys(x['group_id'] for x in train))[:64]
    assert probe_manifest['group_ids']==gids and probe_manifest['sample_ids']==[x['sample_id'] for x in train if x['group_id'] in gids]
    dump(out/'probe_manifest.json',probe_manifest);assert sha(out/'probe_manifest.json')==sha(PREV/'probe_manifest.json')
    population={}
    for split in ['train','dev']:
        rows=read_rows(OLD/f'data/{split}.jsonl');bb=read_rows(OLD/f'baseline/{split}.jsonl');assert [x['sample_id'] for x in rows]==[x['sample_id'] for x in bb]
        assert set(x['condition'] for x in rows)==set(CS)
        population[split]={c:dict(n=sum(x['condition']==c for x in rows),r=sum(x['condition']==c and x['em'] for x in bb),q=sum(x['condition']==c and x['em'] and x['completed_normally'] for x in bb)) for c in CS}
    assert population['dev']['N']['r']+population['dev']['O']['r']==78 and population['train']['D1']['r']+population['train']['D2']['r']==56
    init=torch.load(OLD/'initialization.pt',map_location='cpu',weights_only=False)
    files=[CONFIG,Path('NeuroSep_V6_4_PartialDistractorRepair_Experiment_CodexCLI.md'),out/'probe_manifest.json',out/'masks_weights.json',OLD/'initialization.pt',OLD/'runs/B5/42/schedule.json',OLD/'runs/B6/42/schedule.json',PREV/'probe_manifest.json',PREV/'precheck/hook_kl.json']
    files += [OLD/f'{kind}/{split}.jsonl' for kind in ['data','baseline'] for split in ['train','dev']]
    files += [Path('experiment/src')/x for x in ['run_v6_1_strength_alignment.py','v6_1_update.py','v6_faithfulness_model.py','v6_faithfulness_metrics.py','v6_2_runner.py','v6_2_update.py']]
    files += list(Path('experiment/src').glob('*v6_3*.py'))
    files += list(Path('experiment/src').glob('*v6_4*.py'))
    files += list(Path('experiment/scripts').glob('*v6_4*.py'))
    files += list(Path('experiment/tests').glob('*v6_4*.py'))
    oldp=read(PREV/'protocol.json')
    for path in files:
        if str(path) in oldp['files']:assert sha(path)==oldp['files'][str(path)]
    cfg=cfg|{'schedule_weights':pg}
    dump(out/'protocol.json',dict(config=cfg,files={str(p):sha(p) for p in files},counts=population,schedule_coefficients=totals,beta=init['beta'],initial_direction_sha256=tensor_sha(init['direction']),model_fingerprint=oldp['model_fingerprint'],primary=dict(step=2000,eval_multiplier=2,diagnostic='train_H_D',train_correct_D=56,dev_correct_NO=78),formal_updates=8000,temporary_updates=8,bootstrap_reps=10000,bootstrap_seed=20260913,train_bootstrap=False,registered_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),test_access=False,selection=True,candidate_rule="E025/E05 only; choose smallest passing eta; otherwise null"))
    dump(out/'analysis_registration.json',dict(files={str(p):sha(p) for p in files if 'v6_4' in str(p)},registered_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    log('registered V6.4 fixed eta grid 0/.25/.5/1, formal budget 8000')

def identity(r,rows,folder,split):
    prior=r.stage;r.stage='identity_'+split
    part=[x for c in CS[:3] for x in [y for y in rows if y['condition']==c][:8]]
    a=r.generate(part,folder/'no_hook.jsonl',None);b=r.generate(part,folder/'m0.jsonl',0.)
    old={x['sample_id']:x for x in read_rows(OLD/f'baseline/{split}.jsonl')}
    assert all(x['generated_token_ids']==y['generated_token_ids']==old[x['sample_id']]['generated_token_ids'] and x['padded_prompt_length']==old[x['sample_id']]['padded_prompt_length'] for x,y in zip(a,b))
    r.stage=prior;return dict(n=len(a),matches=len(a),status='PASS')

def metrics(base,pred):
    out=summary(base,pred);lookup={x['sample_id']:x for x in base}
    for c in CS:
        rows=[x for x in pred if x['condition']==c];d=out[c]
        d['F']=d['pure_F']=sum(x['normalized_answer']!=lookup[x['sample_id']]['normalized_answer'] for x in rows)/len(rows)
        d['kept_correct']=d['baseline_correct']-d['harms'];d['kept_wrong']=d['baseline_wrong']-d['repairs']
    correct=out['N']['baseline_correct']+out['O']['baseline_correct'];h=out['N']['harms']+out['O']['harms']
    out['H_NO']=dict(harms=h,baseline_correct=correct,H=h/correct if correct else None)
    out['H_macro']=sum(out[c]['H'] for c in CS[1:])/4 if all(out[c]['H'] is not None for c in CS[1:]) else None
    dcorrect=out['D1']['baseline_correct']+out['D2']['baseline_correct'];dh=out['D1']['harms']+out['D2']['harms']
    out['H_D']=dict(harms=dh,baseline_correct=dcorrect,H=dh/dcorrect if dcorrect else None)
    return out

def precheck(r,cfg,out):
    guard(out)
    if (out/'precheck/complete.json').exists():return
    tr,dv,base,pr=data(out);folder=out/'precheck';opt=reset(r,cfg);r.stage='precheck';fp=r.fingerprint();assert fp==read(out/'protocol.json')['model_fingerprint']
    u=[x for x in tr if x['condition']=='U'][:8];ys=[r.target(x['answers'][0]) for x in u]
    pred,ge=r.generate_batch(u,0.,audit=True)
    with torch.no_grad():_,te=r.forward_answers(u,ys,0.,audit=True)
    assert [sum(v) for v in ge[0]['mask']]==[1]*8
    assert [sum(v) for v in te[0]['mask']]==list(map(len,ys))
    for event in ge[1:]:assert [bool(v[0]) for v in event['mask']]==[event['call']<=len(p['generated_token_ids']) for p in pred]
    n=[x for x in tr if x['condition']=='N'][:8];calls=[];original=r.forward_answers
    def tracked(rows,ys,multiplier=1.,audit=False):
        calls.append(dict(m=multiplier,sample_ids=[x['sample_id'] for x in rows],ys=ys));return original(rows,ys,multiplier,audit)
    r.forward_answers=tracked
    z=r.kl(n,base,multiplier=0.);assert float(z.abs().max())<1e-7
    k=r.kl(n,base,multiplier=2);g=torch.autograd.grad(k.mean(),r.d)[0];assert torch.isfinite(k).all() and torch.isfinite(g).all()
    r.forward_answers=original;assert [x['m'] for x in calls]==[0,0,0,2]
    assert calls[0]['ys']==calls[1]['ys'] and calls[2]['ys']==calls[3]['ys']
    dump(folder/'hook_kl.json',dict(status='PASS',generation=ge,teacher=te,kl_calls=calls,zero_kl_max_abs=float(z.abs().max()),controlled_kl=float(k.mean().detach()),controlled_gradient_norm=float(g.norm()),injection_dtype_check_reused='experiment/outputs/neurosep_v6_1_strength_alignment/v6_1_20260913/precheck/mask_strength.json'))
    del z,k,g
    batch=read(OLD/'runs/B5/42/schedule.json')[0];byid={x['sample_id']:x for x in tr};checks={}
    for method in METHODS:
        opt=reset(r,cfg);r.stage='precheck_update';a=update(r,opt,batch,byid,base,method,1,cfg,2000)
        expected=copy.deepcopy(dict(d=r.d.detach(),optimizer=opt.state_dict(),rng=rng()))
        opt=reset(r,cfg);probe(r,pr,base,cfg,method,folder/f'{method}_probe',opt);r.stage='precheck_update'
        b=update(r,opt,batch,byid,base,method,1,cfg,2000);assert equal(expected,dict(d=r.d.detach(),optimizer=opt.state_dict(),rng=rng()))
        checks[method]=dict(first=a,after_probe=b,exact_state_match=True);log(f'precheck {method} PASS')
    assert r.fingerprint()==fp
    ids={s:identity(r,rows,folder/f'identity_{s}',s) for s,rows in [('train',tr),('dev',dv)]}
    dump(folder/'complete.json',dict(status='PASS',temporary_updates=8,conditions=checks,identity=ids,fingerprint=fp,forward_costs=r.costs))

def train(r,cfg,out,method):
    guard(out);assert read(out/'precheck/complete.json')['status']=='PASS'
    folder=out/f'runs/{method}/42';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    tr,dv,base,pr=data(out);byid={x['sample_id']:x for x in tr};opt=reset(r,cfg);batches=read(OLD/'runs/B5/42/schedule.json');dump(folder/'schedule.json',batches)
    fp=r.fingerprint();assert fp==read(out/'protocol.json')['model_fingerprint'];history=[];start=0;began=time.monotonic();r.costs={}
    if (folder/'resume.pt').exists():
        cp=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False);assert cp['protocol_sha256']==sha(out/'protocol.json')
        with torch.no_grad():r.d.copy_(cp['direction'].to(r.device))
        opt.load_state_dict(cp['optimizer']);restore(cp['rng']);history=cp['history'];start=cp['step'];r.costs=cp['forward_costs']
    def checkpoint(step,name):save(folder/name,dict(step=step,direction=r.d.detach().cpu(),beta=r.beta,optimizer=opt.state_dict(),rng=rng(),history=history,method=method,d_repair_weight=ETAS[method],train_multiplier=2,lambda_kl=1,protocol_sha256=sha(out/'protocol.json'),schedule_sha256=sha(folder/'schedule.json'),forward_costs=copy.deepcopy(r.costs)))
    def reload_check(rows,pred,step,split):
        r.stage='reload_'+split;cp=torch.load(folder/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
        with torch.no_grad():r.d.copy_(cp['direction'].to(r.device))
        lookup={x['sample_id']:x for x in pred};n=0
        for c in CS[:3]:
            part=[x for x in rows if x['condition']==c][:8];again,_=r.generate_batch(part,2)
            assert all(x['generated_token_ids']==lookup[x['sample_id']]['generated_token_ids'] and x['padded_prompt_length']==lookup[x['sample_id']]['padded_prompt_length'] for x in again);n+=len(again)
        return n
    def evaluate(step):
        checkpoint(step,f'checkpoint_step{step}.pt');state=rng();r.stage='dev_generation';pred=r.generate(dv,folder/f'dev_step{step}_m2.jsonl',2)
        summary_=metrics(read_rows(OLD/'baseline/dev.jsonl'),pred);probe(r,pr,base,cfg,method,folder/f'probe_step{step}_m2',opt)
        reloadn=reload_check(dv,pred,step,'dev');repro=None
        if method in ENDPOINTS:
            prev=PREV/f'runs/{ENDPOINTS[method]}/42';ref={x['sample_id']:x for x in read_rows(prev/f'dev_step{step}_m2.jsonl')};old=torch.load(prev/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False)['direction'];d=r.d.detach().cpu()
            repro=dict(method=method,historical_method=ENDPOINTS[method],n=len(pred),token_matches=sum(x['generated_token_ids']==ref[x['sample_id']]['generated_token_ids'] for x in pred),input_boundary_matches=sum(x['prompt_token_ids']==ref[x['sample_id']]['prompt_token_ids'] and x['padded_prompt_length']==ref[x['sample_id']]['padded_prompt_length'] for x in pred),direction_exact=equal(d,old),direction_l2=float((d-old).norm()))
        assert equal(state,rng());dump(folder/f'evaluation_step{step}.json',dict(method=method,step=step,eval_multiplier=2,metrics=summary_,reload_matches=reloadn,reproduction=repro))
    torch.cuda.reset_peak_memory_stats();log(f'formal {method} start={start}')
    if start in cfg['save_steps']:evaluate(start)
    for step in range(start+1,2001):
        r.stage='formal_training';history.append(update(r,opt,batches[step-1],byid,base,method,step,cfg,2000))
        if step%25==0:log(f'{method} step={step}/2000 loss={history[-1]["loss"]:.6f}')
        if step%100==0:checkpoint(step,'resume.pt');dump(folder/'history.json',history)
        if step in cfg['save_steps']:evaluate(step)
    r.stage='train_generation';state=rng();trainpred=r.generate(tr,folder/'train_step2000_m2.jsonl',2)
    reloadn=reload_check(tr,trainpred,2000,'train');assert equal(state,rng())
    dump(folder/'train_evaluation.json',dict(step=2000,eval_multiplier=2,metrics=metrics(list(base.values()),trainpred),reload_matches=reloadn))
    ids={s:identity(r,rows,folder/f'identity_{s}',s) for s,rows in [('train',tr),('dev',dv)]}
    assert r.fingerprint()==fp and int(opt.state[r.d]['step'])==2000
    exposures=collections.Counter(sid for b in batches for ids in b.values() for sid in ids)
    coeff={c:dict(presented=sum(h['terms'][c]['presented'] for h in history),nonzero_ce_coefficients=sum(h['terms'][c]['nonzero_ce_coefficients'] for h in history),ce_coefficient_sum=sum(h['terms'][c]['ce_coefficient_sum'] for h in history),q_exposures=sum(h['terms'][c]['q'] for h in history)) for c in CS}
    dump(folder/'complete.json',dict(status='COMPLETE',method=method,steps=2000,formal_updates=len(history),adam_step=int(opt.state[r.d]['step']),model_fingerprint_before=fp,model_fingerprint_after=fp,train_multiplier=2,lambda_kl=1,identity=ids,elapsed_seconds=time.monotonic()-began,training_seconds=sum(h['seconds'] for h in history),clip_triggered_steps=sum(h['clip_triggered'] for h in history),clip_trigger_fraction=sum(h['clip_triggered'] for h in history)/2000,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak_gpu_bytes=torch.cuda.max_memory_allocated(),forward_costs=r.costs,exposures=dict(exposures),coefficients=coeff,ce_input_tokens=sum(h['ce_input_tokens'] for h in history),kl_both_branches_input_tokens=sum(h['kl_both_branches_input_tokens'] for h in history)))
    if method in ENDPOINTS:
        oldhist=read(PREV/f'runs/{ENDPOINTS[method]}/42/history.json')
        differences=[]
        for oldh,newh in zip(oldhist,history):
            for key in oldh:
                if key!='seconds' and oldh[key]!=newh[key]:differences.append(dict(step=newh['step'],key=key,old=oldh[key],new=newh[key]))
        dump(folder/'endpoint_history_reproduction.json',dict(steps=len(history),exact=not differences,differences=differences,historical_method=ENDPOINTS[method]))
    log(f'{method} complete')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['register','precheck','train','all'],default='all');ap.add_argument('--method',choices=METHODS);ap.add_argument('--out',default=str(OUT));a=ap.parse_args();out=Path(a.out);cfg=yaml.safe_load(CONFIG.read_text())
    register(cfg,out);cfg=read(out/'protocol.json')['config']
    if a.phase=='register':return
    if a.phase=='all':
        began=time.monotonic();env=os.environ.copy();env['CUBLAS_WORKSPACE_CONFIG']=':4096:8';env['PYTHONPATH']='experiment/cache/v6/report_deps:experiment/cache/v6/python_deps:.'
        def launch(phase,gpu,method=None):
            e=env|{'CUDA_VISIBLE_DEVICES':str(gpu)};f=open(out/f'{phase}_{method or "precheck"}_gpu{gpu}.log','a')
            cmd=[sys.executable,'-u','-m','experiment.src.run_v6_4_partial_distractor_repair','--phase',phase,'--out',str(out)]+(['--method',method] if method else [])
            return subprocess.Popen(cmd,env=e,stdout=f,stderr=subprocess.STDOUT),f
        p,f=launch('precheck',6);code=p.wait();f.close();assert code==0,'precheck failed'
        jobs=[launch('train',cfg['gpu_assignment'][m],m) for m in METHODS];codes=[p.wait() for p,f in jobs]
        for p,f in jobs:f.close()
        assert codes==[0]*4,('worker failure',codes)
        dump(out/'execution.json',dict(wall_seconds=time.monotonic()-began,gpu_assignment=cfg['gpu_assignment'],shared_gpu=True,codes=codes))
        subprocess.run([sys.executable,'-m','experiment.scripts.report_v6_4_partial_distractor_repair','--out',str(out)],env=env,check=True);return
    r=CostRunner(cfg)
    dump(out/f'environment_gpu{os.environ["CUDA_VISIBLE_DEVICES"]}_{a.method or a.phase}.json',dict(python=platform.python_version(),torch=torch.__version__,transformers=__import__('transformers').__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],model_revision=cfg['model']['revision']))
    if a.phase=='precheck':precheck(r,cfg,out)
    else:train(r,cfg,out,a.method)
if __name__=='__main__':main()
