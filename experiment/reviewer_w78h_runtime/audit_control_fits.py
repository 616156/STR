"""CPU-only independent audit of all frozen-target transfer direction/control fits."""
import argparse
import math
import os
from pathlib import Path
import time
from transfer_runtime import BASE,CODE,MODELS,TASKS,SEEDS,read,rows,sha,dump


def expected(base):
    directions=[];fits=[]
    for model in MODELS:
        for task in TASKS:
            out=base/'models'/model/task
            for tag in ['T']+[f'S_seed{s}' for s in SEEDS]:directions.append(out/'directions'/f'{tag}.complete.json')
            for which in ('T','S'):
                for seed in SEEDS:
                    tag='T' if which=='T' else f'S_seed{seed}'
                    for method in ('SSV','OPIUM'):fits.append(out/'controls'/f'{tag}_{method}_seed{seed}'/'complete.json')
    return directions,fits


def snapshot(base):
    ds,fs=expected(base)
    progress=[]
    for p in base.glob('models/*/*/controls/*/training.jsonl'):
        records=rows(p)
        if not records:continue
        assert all(math.isfinite(r[k]) for r in records for k in ('loss','gradient_norm','physical_norm')),p
        progress.append(dict(path=str(p),updates=len(records),first_gradient=records[0]['gradient_norm'],
            last_gradient=records[-1]['gradient_norm'],last_loss=records[-1]['loss']))
    result=dict(directions_completed=sum(p.exists() for p in ds),directions_expected=len(ds),
        fits_completed=sum(p.exists() for p in fs),fits_expected=len(fs),fit_progress=progress,
        checked_unix=time.time(),cpu_only=True)
    dump(base/'audits/control_fit_progress.json',result)
    return result


def final_audit(base):
    import torch
    torch.set_num_threads(4)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    direction_files,fit_files=expected(base);assert all(p.exists() for p in direction_files+fit_files)
    frozen=read(base/'runtime_source_freeze.json')
    for path,digest in frozen['files'].items():assert sha(path)==digest,path
    decoder_cache={};tc_hash_cache={};directions=[];fits=[];zero_gradient=[]
    for model in MODELS:
        for task in TASKS:
            out=base/'models'/model/task;protocol=read(out/'protocol.json');radius=protocol['b']
            support=torch.load(out/'support.pt',weights_only=True);assert len(support)==len(support.unique())==256
            assert sha(out/'support.pt')==protocol['support_sha256']
            A=rows(out/'data/target_train.jsonl');B=rows(out/'data/safety_full_train.jsonl')
            assert len(A)==290 and len(rows(out/'data/target_dev.jsonl'))==100
            for tag in ['T']+[f'S_seed{s}' for s in SEEDS]:
                path=out/'directions'/f'{tag}.pt';complete=read(path.with_suffix('.complete.json'))
                assert sha(path)==complete['direction_sha256']
                rep=out/'representations'/path.name;assert sha(rep)==complete['representations_sha256']
                pack=torch.load(path,weights_only=True);features=torch.load(rep,weights_only=True)
                x=features['features'];assert tuple(x.shape[:3])==(290,2,2)
                assert torch.isfinite(x).all() and torch.isfinite(pack['CAA']).all()
                assert torch.equal((x[:,:,0]-x[:,:,1]).mean((0,1)),pack['CAA'])
                assert pack['train_ids']==features['train_ids']==[r['id'] for r in A]
                assert pack['support_reselected_after_TC_training'] is False
                if tag=='T':decoder=None;assert pack['support'] is None
                else:
                    assert torch.equal(pack['support'],support) and torch.equal(features['support'],support)
                    seed=int(tag.split('seed')[1]);tc=(out/'tc'/str(seed)/'best_tc.pt').resolve();key=str(tc)
                    if key not in tc_hash_cache:
                        tc_hash_cache[key]=sha(tc);state=torch.load(tc,weights_only=True,map_location='cpu',mmap=True)
                        decoder_cache[key]=state['w_dec'].index_select(0,support.long()).float().clone();del state
                    decoder=decoder_cache[key];assert pack['tc_sha256']==complete['identity']['tc_sha256']==tc_hash_cache[key]
                raw=pack['CAA'].float();physical=float((raw@decoder).norm()) if decoder is not None else float(raw.norm())
                assert math.isfinite(physical) and physical>1e-10
                assert abs(complete['unit_physical_norm']/radius-1)<2e-5
                directions.append(dict(model=model,task=task,tag=tag,raw_nominal_norm=physical,radius_b=radius,n_A=290,
                    finite=True,CAA_recomputed_exact=True,fixed_support=True,direction_sha256=sha(path)))
                fit_seeds=SEEDS if tag=='T' else (int(tag.split('seed')[1]),)
                for seed in fit_seeds:
                    for method in ('SSV','OPIUM'):
                        folder=out/'controls'/f'{tag}_{method}_seed{seed}';done=read(folder/'complete.json')
                        log=rows(folder/'training_complete.jsonl');saved=torch.load(folder/'vector.pt',weights_only=True)
                        resume=torch.load(folder/'resume.pt',weights_only=False,map_location='cpu')
                        updates=100 if method=='SSV' else 200;epochs=10 if method=='SSV' else 20
                        assert done['updates']==len(log)==updates and done['epochs']==epochs and done['N_A']==290
                        assert done['every_epoch_all_A_once'] and done['backbone_and_TC_frozen']
                        assert resume['epoch']==epochs and len(resume['logs'])==updates
                        assert saved['trained_at_alpha']==1. and saved['b']==radius
                        assert done['vector_sha256']==sha(folder/'vector.pt')
                        assert all(r['update']==i+1 and r['epoch']==i//10+1 for i,r in enumerate(log))
                        assert all(math.isfinite(r[k]) for r in log for k in ('loss','loss_A','loss_B','gradient_norm','physical_norm'))
                        max_error=max(abs(r['physical_norm']/radius-1) for r in log);assert max_error<2e-5
                        v=saved['vector'].float();assert torch.isfinite(v).all() and v.shape==raw.shape
                        norm=float((v@decoder).norm()) if decoder is not None else float(v.norm());assert abs(norm/radius-1)<2e-5
                        if tag!='T':assert torch.equal(saved['support'],support) and done['tc_sha256']==tc_hash_cache[key]
                        else:assert saved['support'] is None and done['tc_sha256'] is None
                        if method=='OPIUM':
                            assert done['N_B']==done['B_coverage']==len(B) and done['lambda']==15
                            assert torch.equal(saved['vector'],resume['vector'])
                        else:
                            dev=[r['dev_loss'] for r in log if 'dev_loss' in r];assert len(dev)==10
                            assert done['best_dev_loss']==min(dev) and torch.equal(saved['vector'],resume['best'])
                        ident=done['identity'];assert ident==resume['identity']
                        assert ident['protocol_sha256']==sha(out/'protocol.json') and ident['direction_sha256']==sha(path)
                        for source,digest in ident['source_sha256'].items():assert sha(source)==digest
                        assert ident['target_train_sha256']==sha(out/'data/target_train.jsonl')
                        assert ident['target_dev_sha256']==sha(out/'data/target_dev.jsonl')
                        assert ident['safety_train_sha256']==sha(out/'data/safety_full_train.jsonl')
                        nonzero=sum(r['gradient_norm']>0 for r in log)
                        if not nonzero:zero_gradient.append(str(folder))
                        fits.append(dict(model=model,task=task,tag=tag,seed=seed,method=method,updates=updates,epochs=epochs,
                            gradient_nonzero_updates=nonzero,physical_norm=norm,radius_b=radius,max_logged_relative_norm_error=max_error,
                            expected_deployment_alpha2_norm=2*radius,backbone_and_TC_frozen=True,vector_sha256=done['vector_sha256'],seconds=done['seconds']))
    assert len(directions)==24 and len(fits)==72
    report=dict(status='PASS',cpu_only=True,directions=directions,fits=fits,TC_sha256=tc_hash_cache,
        zero_gradient_fits=zero_gradient,source_freeze_sha256=sha(base/'runtime_source_freeze.json'),
        scope='Nominal projected physical norm, support, source hashes and fit accounting; clipping can change actual token-wise perturbations',
        independent_auditor_sha256=sha(__file__))
    dump(base/'audits/control_fit_final.json',report)
    print('CONTROL_AUDIT_PASS',len(directions),len(fits),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,default=BASE);parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    while True:
        progress=snapshot(args.base)
        if progress['directions_completed']==24 and progress['fits_completed']==72:break
        if not args.watch:print(progress['directions_completed'],progress['fits_completed']);return
        time.sleep(30)
    final_audit(args.base)

if __name__=='__main__':main()
