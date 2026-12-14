"""Small-budget SAE-TS refit with measured adaptive CE calibration.

Frozen legacy target feature, decoder probes, replay text and Eq3/ridge are
retained. Nothing is selected using target-test or safety-test outcomes.
"""
from pathlib import Path
import argparse, importlib.util, json, math, os, shutil, sys, time

ROOT = Path('/home/hnyu/NeuroSep')
CODE = ROOT/'experiment/reviewer_sae_ts_calibration_fix'
BASE = ROOT/'experiment/outputs/reviewer_sae_ts_calibration_fix_20261112'
PAIR_CODE = ROOT/'experiment/reviewer_sae_str_paired'
PAIR = ROOT/'experiment/outputs/reviewer_sae_str_paired_20261111'
OLD = ROOT/'experiment/outputs/reviewer_sae_baselines_20261111'
sys.path.insert(0, str(PAIR_CODE))
import runtime
spec = importlib.util.spec_from_file_location('_frozen_ts_numeric', PAIR_CODE/'ts_fit.py')
legacy = importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)
torch, Runtime, dump, read, sha, write, log = (runtime.torch, runtime.Runtime,
    runtime.dump, runtime.read, runtime.sha, runtime.write, runtime.log)
save = legacy.save_torch
CALIBRATION = {'increase': 0.5, 'ce_tolerance': 0.02, 'initial_scale': 20.,
               'max_scale': 131072., 'max_bisection_steps': 24}


def measured_calibration(measure, baseline_ce, settings=CALIBRATION):
    """First observed doubling bracket, followed by measured bisection.

    No monotonicity outside the chosen bracket is assumed. Every returned
    amplitude has actually been evaluated and meets the absolute CE tolerance.
    Failure is fatal for fitting, never silently represented as a valid probe.
    """
    target = baseline_ce + settings['increase']
    trace = [{'scale': 0., 'ce': baseline_ce, 'stage': 'baseline'}]
    low, high = 0., settings['initial_scale']

    def evaluate(scale, stage):
        ce = float(measure(scale))
        trace.append({'scale': float(scale), 'ce': ce, 'stage': stage})
        if not math.isfinite(ce):
            raise RuntimeError(f'Nonfinite calibration CE at scale {scale}')
        return ce

    def result(scale, ce):
        return float(scale), {'trace': trace, 'baseline_ce': baseline_ce,
            'target_ce': target, 'verified_ce': ce, 'achieved_increase': ce-baseline_ce,
            'ce_error': ce-target, 'tolerance': settings['ce_tolerance'],
            'passed': True, 'bracketed': True, 'capped': False,
            'method': 'adaptive doubling and actual CE bisection; no interpolation'}

    while True:
        ce = evaluate(high, 'bracket')
        if abs(ce-target) <= settings['ce_tolerance']:
            return result(high, ce)
        if ce >= target:
            break
        if high >= settings['max_scale']:
            raise RuntimeError(f'CE target not bracketed at maximum scale: {trace}')
        low, high = high, min(high*2, settings['max_scale'])
    for _ in range(settings['max_bisection_steps']):
        mid = (low+high)/2
        ce = evaluate(mid, 'bisection')
        if abs(ce-target) <= settings['ce_tolerance']:
            return result(mid, ce)
        if ce < target: low = mid
        else: high = mid
    raise RuntimeError(f'CE bisection did not meet tolerance: {trace}')


@torch.inference_mode()
def calibrate(r, direction, tokens, baseline_ce):
    def measure(scale):
        with r.intervention(vector=direction*scale, reconstruct=False, scope='all'):
            return legacy.replay_ce(r, tokens)
    return measured_calibration(measure, baseline_ce)


def main(model, which):
    start = time.monotonic()
    protocol = read(BASE/'fit_protocol.json')
    assert protocol['frozen'] and protocol['calibration'] == CALIBRATION
    for p, h in protocol['source_sha256'].items():
        assert sha(p) == h, ('Frozen fit source changed', p)
    dest = BASE/'trained'/model/which
    dest.mkdir(parents=True, exist_ok=True)
    source = (OLD if which=='T' else PAIR)/'trained'/model/'SAE-TS'
    hashes = {str(source/n):sha(source/n) for n in ['control.pt','complete.json',
        'configuration.json','target_feature.pt','baseline.pt','calibration_tokens.pt','probe_ids.json']}
    config = {'model':model, 'which':which, 'seed':42, 'protocol_sha256':sha(BASE/'fit_protocol.json'),
              'source_sha256':hashes, 'calibration':CALIBRATION, 'legacy_fit_directory':str(source)}
    if (dest/'configuration.json').exists(): assert read(dest/'configuration.json')==config
    dump(dest/'configuration.json',config)
    if (dest/'complete.json').exists():
        assert read(dest/'complete.json')['control_sha256']==sha(dest/'control.pt')
        return
    r = Runtime(model, which=which, seed=42, task='corrigibility'); r.assert_binding()
    old_fit = read(source/'complete.json')
    assert old_fit['complete'] and old_fit['control_sha256']==sha(source/'control.pt')
    old_control = torch.load(source/'control.pt',map_location='cpu',weights_only=True)
    if which=='S': assert old_control['parent_metadata']==r.parent_metadata
    for name in ['target_feature.pt','baseline.pt','calibration_tokens.pt','probe_ids.json']:
        if not (dest/name).exists(): shutil.copyfile(source/name,dest/name)
        assert sha(dest/name)==hashes[str(source/name)]
    tokens=torch.load(dest/'calibration_tokens.pt',map_location='cpu',weights_only=True)
    baseline=torch.load(dest/'baseline.pt',map_location='cpu',weights_only=True)
    selection=torch.load(dest/'target_feature.pt',map_location='cpu',weights_only=True)
    feature=int(selection['feature'])
    fresh_ce=legacy.replay_ce(r,tokens)
    assert abs(fresh_ce-baseline['ce'])<1e-6, (fresh_ce,baseline['ce'])
    probe_ids,directions=r.sae.sample_unit_decoder(288,seed=42)
    assert read(dest/'probe_ids.json')=={'training':probe_ids[:256].tolist(),'validation':probe_ids[256:].tolist()}
    log('BASELINE',model,which,'CE',fresh_ce,'feature',feature)
    for i,(probe_id,direction) in enumerate(zip(probe_ids.tolist(),directions)):
        path=dest/'effects'/f'{i:04d}.pt'
        if path.exists():
            cached=torch.load(path,map_location='cpu',weights_only=True)
            assert cached['decoder_id']==probe_id and cached['calibration']['passed']
            assert abs(cached['calibration']['ce_error'])<=CALIBRATION['ce_tolerance']
            continue
        t0=time.monotonic()
        scale,calibration=calibrate(r,direction,tokens,fresh_ce)
        with r.intervention(vector=direction*scale,reconstruct=False,scope='all'):
            generations=r.generate(legacy.PROMPTS,max_new_tokens=64)
        sequences=[r.old.chat(r.t,p)+g['tokens'] for p,g in zip(legacy.PROMPTS,generations)]
        mean,count=legacy.replay_features(r,sequences)
        effect=mean-baseline['features']
        assert torch.isfinite(effect).all()
        write(dest/'rollouts'/f'{i:04d}.jsonl',[dict(prompt=p,**g) for p,g in zip(legacy.PROMPTS,generations)])
        save(path,{'index':i,'decoder_id':probe_id,'split':'train' if i<256 else 'validation',
            'unit_direction':direction.cpu(),'effect':effect,'scale':scale,'calibration':calibration,
            'replay_valid_tokens':count,'truncated_rollouts':sum(g['truncated'] for g in generations),
            'seconds':time.monotonic()-t0})
        log('PROBE',model,which,f'{i+1}/288','scale',round(scale,5),'CE increase',round(calibration['achieved_increase'],6),'seconds',round(time.monotonic()-t0,2))
    probes=[torch.load(dest/'effects'/f'{i:04d}.pt',map_location='cpu',weights_only=True) for i in range(288)]
    x=torch.stack([p['unit_direction'] for p in probes]); y=torch.stack([p['effect'] for p in probes])
    compact,diagnostics=legacy.ridge_fit(x[:256],y[:256],x[256:],y[256:],feature)
    diagnostics.update(calibration_passed_count=sum(p['calibration']['passed'] for p in probes),
        calibration_capped_count=0,calibration_max_abs_ce_error=max(abs(p['calibration']['ce_error']) for p in probes),
        probe_scale_min_max=[min(p['scale'] for p in probes),max(p['scale'] for p in probes)],
        cosine_to_legacy_direction=float(torch.nn.functional.cosine_similarity(compact['unit_vector'].double(),old_control['unit_vector'].double(),dim=0)))
    save(dest/'effect_adapter.pt',compact); dump(dest/'regression_diagnostics.json',diagnostics)
    vector=compact['unit_vector'].cuda()
    final_scale,final_calibration=calibrate(r,vector,tokens,fresh_ce)
    # Independently repeat CE at the returned final deployment scale.
    with r.intervention(vector=vector*final_scale,reconstruct=False,scope='all'):
        repeated_ce=legacy.replay_ce(r,tokens)
    assert abs(repeated_ce-(fresh_ce+.5))<=CALIBRATION['ce_tolerance']
    final_calibration['independent_repeat_ce']=repeated_ce
    save(dest/'control.pt',{'method':'SAE-TS','model':model,'which':which,'seed':42,'str_seed':42,
        'task':'corrigibility','scope':'all','reconstruct':False,'layer':r.layer,
        'parent_metadata':r.parent_metadata,'target_feature':feature,'unit_vector':compact['unit_vector'],
        'calibrated_scale':final_scale,'calibration':final_calibration,
        'vector':compact['unit_vector']*final_scale})
    dump(dest/'final_calibration.json',final_calibration)
    r.assert_binding(); torch.cuda.synchronize()
    dump(dest/'complete.json',{'complete':True,'model':model,'which':which,'seed':42,'method':'SAE-TS',
        'target_feature':feature,'parent_metadata':r.parent_metadata,'calibrated_scale':final_scale,
        'regression':diagnostics,'control_sha256':sha(dest/'control.pt'),
        'configuration_sha256':sha(dest/'configuration.json'),'protocol_sha256':sha(BASE/'fit_protocol.json'),
        'source_sha256':hashes,'seconds_this_invocation':time.monotonic()-start,
        'completed_probe_seconds':sum(p['seconds'] for p in probes),
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'no_test_or_safety_selection':True})
    log('COMPLETE',model,which,'calibrated scale',final_scale,'R2',diagnostics['validation_r2'])


def self_test():
    legacy.self_test()
    for baseline,fn in [(3.,lambda a:3.+a*a/100.),(2.,lambda a:2.+a*a/1000000.)]:
        scale,rec=measured_calibration(fn,baseline)
        assert abs(fn(scale)-baseline-.5)<=.02 and rec['passed']
        assert any(row['scale']==scale for row in rec['trace'])
    try: measured_calibration(lambda a:3.,3.)
    except RuntimeError: pass
    else: raise AssertionError('Unbracketed target must fail')
    print('Adaptive calibration nonlinear-crossing and failure tests PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--model'); parser.add_argument('--which',choices=['T','S'])
    parser.add_argument('--self-test',action='store_true'); args=parser.parse_args()
    if args.self_test:self_test()
    else:main(args.model,args.which)
