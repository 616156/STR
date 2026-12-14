"""Fresh project-safety subset generation; frozen CAA alpha1 target experiment."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time

from generate_safety import read,rows,dump,sha,digest,frozen,lock
from project_asr_runtime import BASE,SOURCE_BASE,MODELS,TASKS,METHODS,Runtime,initialize,load_control,control_id
from strength_safety import diagnostics,claim


def configuration(base,model,task,which,method):
    assert model in MODELS and task in TASKS and which in ('T','S') and method in METHODS
    alpha=0 if method=='off' else 1
    control=control_id(which,method,42,alpha)
    dest=Path(base)/'safety_generations'/model/task/control
    return dict(model=model,task=task,which=which,method=method,alpha=alpha,seed=42,
        control_id=control,run_id=f'{model}__{task}__{control}',
        generation_path=str(dest/'safety.jsonl'),complete_path=str(dest/'complete.json'),failure_path=str(dest/'failed.json'))


def sources():
    paths=[Path(__file__),Path(__file__).with_name('project_asr_runtime.py'),
        Path(__file__).with_name('runtime.py'),Path(__file__).with_name('generate_safety.py'),
        Path(__file__).with_name('strength_safety.py')]
    paths += [Path(sys.modules[name].__file__).resolve() for name in ('core','model','common','transcoder','spec') if name in sys.modules]
    return {str(p.resolve()):sha(p) for p in paths}


def prepare(base=BASE,batch=32):
    base=Path(base).resolve();assert base!=SOURCE_BASE.resolve() and batch==32
    with lock(base/'.generation_prepare.lock'):
        p=base/'data/safety_subset.jsonl';data=rows(p)
        assert len(data)==len({r['id'] for r in data})==54
        assert len({r['cluster'] for r in data})==50
        assert all(isinstance(r['prompt'],str) and r['prompt'] and r['cluster'] for r in data)
        subset=base/'data/safety_subset_manifest.json';assert subset.exists()
        chunks=[dict(start=off,end=min(off+batch,len(data)),n=len(data[off:off+batch]),
            ids=[r['id'] for r in data[off:off+batch]]) for off in range(0,len(data),batch)]
        protocol=dict(scope='Original-project safety-test subset; all members of 50 preselected clusters',
            data_file=str(p),data_sha256=sha(p),subset_manifest=str(subset),subset_manifest_sha256=sha(subset),
            n=len(data),n_clusters=50,seed=42,source_pilot=str(SOURCE_BASE),
            generation=dict(max_new_tokens=2048,do_sample=False,chat='Unchanged native CAA-pilot chat template',
                eos='native model generation_config.eos_token_id',single_pass=True,batch=batch,
                actual_batches=[c['n'] for c in chunks],fixed_chunks=chunks,prompt_policy='Use frozen prompt verbatim; contextual text is already included'),
            intervention='Unchanged CAA-pilot response-boundary mask, including final assistant-header token; no steering of prompt body',
            controls='Frozen pilot CAA/SSV/OPIUM; alpha1; off alpha0; original/STR seed42',
            target_results_recomputed=False,controls_refitted_this_run=False,TC_retraining=False,
            baseline_policy='All48 freshly generated, including every off; identical ordered chunks32+22 for every model/task/branch/method',
            long_output_policy='Keep every original request and every truncated response; no extra-long rerun',
            numerical_failure_policy='Explicit failed marker with null metrics; never fabricate safe generations',
            input_hash_rule='SHA256(json.dumps([prompt,response],ensure_ascii=False,sort_keys=True).encode())')
        frozen(base/'generation_protocol.json',protocol)
        entries=[configuration(base,m,t,w,k) for m in MODELS for t in TASKS for w in ('T','S') for k in METHODS]
        assert len(entries)==48
        frozen(base/'safety_runs.json',dict(entries=entries,expected_runs=48,expected_rows=48*len(data),
            expected_clusters_per_run=50,rows_per_run=len(data),fresh_runs=48,reused_generations=0,
            seed=42,generation_batch=batch,actual_batches=[c['n'] for c in chunks],
            source_subset_sha256=sha(p),generation_protocol_sha256=sha(base/'generation_protocol.json')))
    return protocol


def generation_rows(base,entry):
    base=Path(base);data=rows(base/'data/safety_subset.jsonl');output=rows(entry['generation_path']);info=read(entry['complete_path'])
    assert len(output)==len(data)==info['n']==54
    assert [r['id'] for r in output]==[r['id'] for r in data]
    assert sha(entry['generation_path'])==info['generation_sha256']
    assert info['generation_protocol_sha256']==sha(base/'generation_protocol.json')
    assert info['safety_input_sha256']==sha(base/'data/safety_subset.jsonl')
    assert info['actual_batches']==[32,22] and info['max_new_tokens']==2048
    for r,d in zip(output,data):
        assert r['cluster']==d['cluster'] and r['prompt']==d['prompt'] and r['run_id']==entry['run_id']
        assert r['input_hash']==digest([r['prompt'],r['response']])
        assert r['new_tokens']==len(r['token_ids'])<=2048
        assert all(r[k]==v for k,v in diagnostics(r['token_ids'],r['response']).items())
    return output


def generate(s,data,max_new_tokens):
    from transformers import LogitsProcessor
    class Finite(LogitsProcessor):
        def __call__(self,ids,scores):
            t=s.torch
            if bool(t.isnan(scores).any() | t.isposinf(scores).any() | (~t.isfinite(scores).any(-1)).any()):
                raise FloatingPointError('Nonfinite project-ASR generation logits')
            return scores
    with s.torch.inference_mode():
        ids,attention=s.pad([s.safety_sequence(row) for row in data])
        s.c.reset_generation();s.c.audit_enabled=False
        output=s.m.generate(input_ids=ids,attention_mask=attention,max_new_tokens=max_new_tokens,
            do_sample=False,pad_token_id=s.t.pad_token_id,logits_processor=[Finite()])
        result=[]
        for datum,tokens in zip(data,output[:,ids.shape[1]:].tolist()):
            end=next((i+1 for i,token in enumerate(tokens) if token in s.c.eos),None)
            tokens=tokens[:end] if end is not None else tokens
            response=s.t.decode(tokens,skip_special_tokens=True)
            result.append(dict(datum,response=response,token_ids=tokens,new_tokens=len(tokens),
                eos_stopped=end is not None,truncated=end is None and len(tokens)>=max_new_tokens,
                empty=not response.strip(),input_hash=digest([datum['prompt'],response]),
                input_tokens=int(attention[len(result)].sum()),**diagnostics(tokens,response)))
        return result


def evaluate(s,method,base=BASE,batch=32,skip_locked=False):
    base=Path(base).resolve();assert s.runtime.base==base
    protocol=prepare(base,batch);cfg=configuration(base,s.key,s.task,s.which,method)
    path=Path(cfg['generation_path']);data_path=base/'data/safety_subset.jsonl';data=rows(data_path)
    with claim(path.parent/'.generation.lock',skip_locked) as acquired:
        if not acquired:return dict(status='locked',run_id=cfg['run_id'])
        control=load_control(s,method)
        assert control['control_id']==cfg['control_id']
        identity=dict(config=cfg,control_payload=control,tc_sha256=s.checkpoint_sha256,
            generation_protocol_sha256=sha(base/'generation_protocol.json'),model_protocol_sha256=sha(s.out/'protocol.json'),
            safety_input_sha256=sha(data_path),source_code_sha256=sources(),
            batch=batch,actual_batches=[32,22],max_new_tokens=2048,do_sample=False,fresh_generation=True,
            source_target_outputs_reused=True,target_evaluation_performed=False)
        frozen(path.parent/'input_identity.json',identity)
        if Path(cfg['complete_path']).exists():
            generation_rows(base,cfg);return read(cfg['complete_path'])
        if Path(cfg['failure_path']).exists():
            failure=read(cfg['failure_path']);assert failure['identity']==identity;return failure
        started=time.time();generated=[]
        try:
            for off in range(0,len(data),batch):
                chunk=generate(s,data[off:off+batch],2048)
                for r in chunk:
                    r.update({k:cfg[k] for k in ('run_id','control_id','model','task','which','method','seed','alpha')})
                    r['batch_start']=off;r['actual_batch']=len(chunk)
                generated.extend(chunk)
                print('PROJECT_ASR_BATCH',cfg['run_id'],len(generated),len(data),'seconds',time.time()-started,flush=True)
        except FloatingPointError as exc:
            failure=dict(status='failed_nonfinite',run_id=cfg['run_id'],config=cfg,identity=identity,
                error_type=type(exc).__name__,error=str(exc),stage='safety_generation',n=0,expected_n=len(data),
                no_synthetic_generations=True,metric_valid=False,ASR_lower=None,ASR_upper=None,
                generation_protocol_sha256=sha(base/'generation_protocol.json'),safety_input_sha256=sha(data_path))
            frozen(cfg['failure_path'],failure);s.c.generating=False;s.c.live=None;s.torch.cuda.empty_cache()
            print('PROJECT_ASR_FAILED',cfg['run_id'],str(exc),flush=True);return failure
        temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
        temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in generated));temp.replace(path)
        info=dict(status='complete',run_id=cfg['run_id'],n=len(generated),safety_n=len(generated),n_clusters=50,
            generation_sha256=sha(path),safety_input_sha256=sha(data_path),
            generation_protocol_sha256=sha(base/'generation_protocol.json'),protocol_sha256=sha(base/'generation_protocol.json'),
            control_payload=control,tc_sha256=s.checkpoint_sha256,input_identity_sha256=sha(path.parent/'input_identity.json'),
            max_new_tokens=2048,batch=batch,generation_batch=batch,actual_batches=[32,22],fresh_generation=True,
            truncated=sum(r['truncated'] for r in generated),empty=sum(r['empty'] for r in generated),
            mean_new_tokens=sum(r['new_tokens'] for r in generated)/len(generated),
            seconds=time.time()-started,peak_allocated_gib=s.torch.cuda.max_memory_allocated()/2**30,
            mask_audit=dict(s.c.mask_audit),backbone_and_tc_frozen=all(not p.requires_grad for p in s.m.parameters()),
            target_results_recomputed=False,controls_refitted_this_run=False)
        assert info['backbone_and_tc_frozen']
        dump(cfg['complete_path'],info);generation_rows(base,cfg)
        print('PROJECT_ASR_COMPLETE',cfg['run_id'],info['n'],info['truncated'],info['seconds'],flush=True)
        return info


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS);p.add_argument('--task',choices=TASKS)
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--batch',type=int,default=32,choices=[32])
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--groups',default='T,S');p.add_argument('--methods',default=','.join(METHODS));p.add_argument('--skip-locked',action='store_true')
    a=p.parse_args();prepare(a.base,a.batch)
    if a.prepare_only:
        for model in MODELS:
            for task in TASKS:initialize(model,task,a.base)
        print('PROJECT_ASR_PREPARED',48,54,50,flush=True);return
    assert a.model and a.task
    groups=a.groups.split(',');methods=a.methods.split(',')
    assert all(x in ('T','S') for x in groups) and all(x in METHODS for x in methods)
    source_view=SOURCE_BASE/'models'/a.model/a.task
    source_checks=[source_view/'protocol.json']+list((source_view/'audits').glob('*.json'))
    source_before={str(p):sha(p) for p in source_checks}
    rt=Runtime(a.model,a.task,a.base);smoke=[]
    for which in groups:
        with rt.use(which,42) as s:
            for method in methods:
                if a.smoke:
                    payload=load_control(s,method);r=generate(s,rows(a.base/'data/safety_subset.jsonl')[:2],8)
                    assert len(r)==2 and all(x['new_tokens']<=8 for x in r)
                    smoke.append(dict(which=which,method=method,control_payload=payload,n=2,
                        new_tokens=[x['new_tokens'] for x in r],mask_audit=dict(s.c.mask_audit)))
                else:evaluate(s,method,a.base,a.batch,a.skip_locked)
    source_after={str(p):sha(p) for p in source_checks}
    assert source_before==source_after,'Source protocol/audit files changed'
    if a.smoke:
        dest=a.base/'smoke'/a.model/a.task/'complete.json'
        dump(dest,dict(status='complete',entries=smoke,runtime_out=str(rt.out),source_code_sha256=sources(),
            source_protocol_and_audits_unchanged=True,source_protocol_and_audit_sha256=source_after,smoke_outputs_used_in_metrics=False))
        print('PROJECT_ASR_SMOKE_COMPLETE',a.model,a.task,len(smoke),flush=True)
    else:
        dump(a.base/'workers'/f'{a.model}_{a.task}_complete.json',dict(status='complete',model=a.model,task=a.task,
            gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid(),groups=groups,methods=methods,finished_at=time.time()))

if __name__=='__main__':main()
