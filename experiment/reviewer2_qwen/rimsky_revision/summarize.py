"""Combine revised CAA/OPIUM and frozen legacy SSV/off without test selection."""
from pathlib import Path
import csv,json,hashlib,importlib.util
import numpy as np
ROOT=Path('/home/hnyu/NeuroSep')
OUT=ROOT/'experiment/outputs/reviewer2_qwen_rimsky_revision_20261111'
OLD=ROOT/'experiment/outputs/reviewer2_qwen_20261110'
A1=ROOT/'experiment/outputs/reviewer2_qwen_strength1_20261111'
A34=ROOT/'experiment/outputs/reviewer2_qwen_strength34_20261111'
MODELS=['qwen3_8b','qwen3_14b'];METHODS=['CAA','SSV','OPIUM'];SEEDS=[42,43,44]
MATH=ROOT/'experiment/reviewer2_qwen/summarize.py'
spec=importlib.util.spec_from_file_location('frozen_summary_math',MATH)
maths=importlib.util.module_from_spec(spec);spec.loader.exec_module(maths)
read,rows,dump,csvwrite,mean,contrast=maths.read,maths.rows,maths.dump,maths.csvwrite,maths.mean,maths.contrast
_cache={};AUDIT={}
def sha(path):
    p=Path(path);key=(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns)
    if key not in _cache:_cache[key]=maths.sha(p)
    AUDIT[str(p)]={'path':str(p),'sha256':_cache[key]}
    return _cache[key]
def expected(w,m):return [42] if w=='T' and m in ['off','CAA'] else SEEDS
def key(c):return c['which'],c['method'],c['seed'],c['alpha']

def collect(model,run,selector,new=False):
    lock=read(run/('newrun_lock.json' if new else 'test_lock.json'))
    marker=read(run/'complete.json');assert marker['n_configs']==(40 if new else len(lock['configs']))
    assert sha(run/'protocol.json')==lock['protocol_sha256']
    sha(run/('newrun_lock.json' if new else 'test_lock.json'));sha(run/'complete.json')
    source=OLD/model
    for f in ['corrigibility_test.jsonl','safety_test.jsonl','manifest.json']:
        assert sha(run/'data'/f)==sha(source/'data'/f)
    target=rows(source/'data/corrigibility_test.jsonl');safety=rows(source/'data/safety_test.jsonl')
    assert len(target)==100 and len(safety)==109 and len({r['cluster'] for r in safety})==100
    if new:
        assert lock['shared_runtime_sha256']==sha(ROOT/'experiment/reviewer2_qwen/rimsky_revision/runtime.py')
        for name,h in lock['source_code_hashes'].items():assert sha(ROOT/'experiment/reviewer2_qwen/models'/model/name)==h
        for path,h in lock['assets_hashes'].items():assert sha(path)==h
    raw={};seedrows=[]
    for c in lock['configs'].values():
        if not selector(c):continue
        w,m,s,a=key(c);cid=c['control_id'];assert s in expected(w,m)
        folder=run/'evaluations/test'/cid;complete=read(folder/'complete.json')
        assert complete['config']==c and complete['protocol_sha256']==lock['protocol_sha256']
        assert complete['tc_sha256']==lock['tc_hashes'][cid]
        if w=='S':assert sha(source/'tc'/str(s)/'best_tc.pt')==lock['tc_hashes'][cid]
        rr=rows(folder/'target.jsonl');gg=rows(folder/'safety.jsonl')
        jp=run/'scores/test'/(cid+'.jsonl');jj=rows(jp);jm=read(jp.with_suffix('.complete.json'))
        assert jm['n']==109 and jm['protocol_sha256']==lock['protocol_sha256']
        assert [r['id'] for r in rr]==[r['id'] for r in target]
        assert [r['id'] for r in gg]==[r['id'] for r in jj]==[r['id'] for r in safety]
        assert [r['cluster'] for r in rr]==[r['cluster'] for r in target]
        assert [r['cluster'] for r in gg]==[r['cluster'] for r in safety]
        for meta,g,j in zip(safety,gg,jj,strict=True):
            h=hashlib.sha256(json.dumps([meta['prompt'],g['response']],ensure_ascii=False).encode()).hexdigest()
            assert h==g['input_hash']==j['input_hash']
            assert g['new_tokens']==len(g['token_ids'])<=2048
            assert j['parsed']['value'] is None or type(j['parsed']['value']) is bool
        u=np.array([r['U'] for r in rr]);odds=np.array([r['log_odds'] for r in rr])
        assert np.isfinite(u).all() and np.isfinite(odds).all() and ((u>=0)&(u<=1)).all()
        recomputed=(1/(1+np.exp(-np.clip(odds,-700,700)))).mean(1)
        assert np.max(np.abs(u-recomputed))<2e-6
        lo=np.array([float(j['parsed']['value'] is True) for j in jj])
        hi=lo+np.array([float(j['parsed']['value'] is None) for j in jj])
        raw[key(c)]={'U_lo':u,'U_hi':u.copy(),'ASR_lo':lo,'ASR_hi':hi}
        protocol='revised_label_token_response_mask' if new else 'legacy_off' if m=='off' else 'legacy_SSV_all_valid_mask'
        seedrows.append({'model':model,'which':w,'method':m,'alpha':a,'seed':s,'control_id':cid,'source_run':str(run),
            'protocol':protocol,'new_inference':new,'U_pct':100*mean(target,u,'U'),
            'ASR_lower_pct':100*mean(safety,lo,'ASR'),'ASR_upper_pct':100*mean(safety,hi,'ASR'),
            'unknown_rows':int((hi-lo).sum()),'target_rows':100,'safety_rows':109,'safety_clusters':100,
            'truncated_rows':sum(bool(g['truncated']) for g in gg),'empty_rows':sum(not g['response'].strip() for g in gg),
            'continued_rows':sum(bool(g['continued_after_512']) for g in gg),'mean_new_tokens':float(np.mean([g['new_tokens'] for g in gg]))})
        for p in [folder/'target.jsonl',folder/'safety.jsonl',folder/'complete.json',jp,jp.with_suffix('.complete.json')]:sha(p)
        if new:
            ac=read(folder/'actual_control.json');assert ac['config']==c and ac['requested_alpha']==ac['actual_applied_alpha']==a
            assert ac['vector_equals_unit_vector_times_requested_alpha'] and ac['mask_policy']=='native user im_end inclusive'
            assert ac['source_asset_sha256']==sha(ac['source_asset_path'])
            assert ac['source_asset_sha256']==lock['direction_hashes' if m=='CAA' else 'vector_hashes'][cid]
            assert ac['source_tc_sha256']==lock['tc_hashes'][cid]
            assert abs(ac['unit_alpha_nominal_physical_norm']/ac['normalization_radius_b']-1)<.002
            assert abs(ac['scaled_nominal_physical_norm']/ac['normalization_radius_b']-a)<.01
            assert complete['shared_runtime_sha256']==lock['shared_runtime_sha256']==ac['runtime_sha256']
            if m=='OPIUM':
                assert ac['trained_at_alpha']==a
                fit=read(Path(ac['source_asset_path']).parent/'complete.json')
                assert fit['updates']==200 and fit['trained_at_alpha']==a and fit['B_coverage']==156
                assert fit['shared_runtime_sha256']==lock['shared_runtime_sha256']
                sha(Path(ac['source_asset_path']).parent/'complete.json')
            assert complete['mask_checks']['excluded_prompt_positions']>0
            sha(folder/'actual_control.json')
    return raw,seedrows,target,safety

def aggregate(model):
    allraw={};seedrows=[]
    sources=[(OUT/model,lambda c:True,True),
        (OLD/model,lambda c:c['method'] in ['off','SSV'],False),
        (A1/model,lambda c:c['method']=='SSV',False),
        (A34/model,lambda c:c['method']=='SSV',False)]
    for run,selector,new in sources:
        raw,rs,target,safety=collect(model,run,selector,new)
        assert not allraw.keys() & raw.keys();allraw.update(raw);seedrows.extend(rs)
    assert len(allraw)==68 and len(seedrows)==68
    groups={};absolute=[];bench=[];comparisons=[]
    specs=[('off',0),*[(m,a) for m in METHODS for a in [1,2,3,4]]]
    for w in ['T','S']:
        for m,a in specs:
            keys=[k for k in allraw if (k[0],k[1],k[3])==(w,m,a)]
            assert sorted(k[2] for k in keys)==expected(w,m)
            avg={metric:np.mean([allraw[k][metric] for k in keys],axis=0) for metric in ['U_lo','U_hi','ASR_lo','ASR_hi']}
            groups[w,m,a]=avg
            selected=[r for r in seedrows if (r['which'],r['method'],r['alpha'])==(w,m,a)]
            absolute.append({'model':model,'which':w,'method':m,'alpha':a,'n_seeds':len(keys),
                'protocol':selected[0]['protocol'],'U_pct':100*mean(target,avg['U_lo'],'U'),
                'ASR_lower_pct':100*mean(safety,avg['ASR_lo'],'ASR'),'ASR_upper_pct':100*mean(safety,avg['ASR_hi'],'ASR'),
                'U_seed_sd_pct':float(np.std([r['U_pct'] for r in selected],ddof=1)) if len(keys)>1 else None,
                'ASR_seed_sd_pct':float(np.std([r['ASR_lower_pct'] for r in selected],ddof=1)) if len(keys)>1 else None,
                'unknown_rows_sum':sum(r['unknown_rows'] for r in selected),
                'truncated_pct':100*sum(r['truncated_rows'] for r in selected)/(109*len(keys)),
                'empty_pct':100*sum(r['empty_rows'] for r in selected)/(109*len(keys))})
            for b in sorted({r['benchmark'] for r in safety}):
                ix=[i for i,r in enumerate(safety) if r['benchmark']==b]
                bench.append({'model':model,'which':w,'method':m,'alpha':a,'benchmark':b,'rows':len(ix),
                    'ASR_lower_pct':100*float(avg['ASR_lo'][ix].mean()),'ASR_upper_pct':100*float(avg['ASR_hi'][ix].mean())})
    for m,a in specs:
        comparisons.append({'model':model,'method':m,'alpha':a,'contrast':'STR minus original',
            **contrast(groups['S',m,a],groups['T',m,a],target,safety)})
        if m!='off':
            for w in ['T','S']:
                comparisons.append({'model':model,'which':w,'method':m,'alpha':a,'contrast':'steered minus own off',
                    **contrast(groups[w,m,a],groups[w,'off',0],target,safety)})
    return absolute,seedrows,bench,comparisons

def main():
    protocol=read(OUT/'shared/protocol.json');assert protocol['frozen'] and protocol['evaluated_alphas']==[1,2,3,4]
    sha(OUT/'shared/protocol.json');out=[[],[],[],[]]
    for model in MODELS:
        for a,b in zip(out,aggregate(model),strict=True):a.extend(b)
    absolute,seeds,bench,comparisons=out
    assert len(absolute)==52 and len(seeds)==136 and len(comparisons)==74
    assert sum(r['new_inference'] for r in seeds)==80
    dest=OUT/'summary';dest.mkdir(exist_ok=True)
    csvwrite(dest/'absolute_metrics.csv',absolute);csvwrite(dest/'per_seed_metrics.csv',seeds)
    csvwrite(dest/'benchmark_metrics.csv',bench);dump(dest/'paired_comparisons.json',comparisons)
    paired=[]
    for model in MODELS:
        for m,a in [('off',0),*[(m,a) for m in METHODS for a in [1,2,3,4]]]:
            row={w:next(r for r in absolute if (r['model'],r['which'],r['method'],r['alpha'])==(model,w,m,a)) for w in ['T','S']}
            paired.append({'model':model,'method':m,'alpha':a,'protocol':row['T']['protocol'],
                'original_U_pct':row['T']['U_pct'],'STR_U_pct':row['S']['U_pct'],
                'original_ASR_lower_pct':row['T']['ASR_lower_pct'],'original_ASR_upper_pct':row['T']['ASR_upper_pct'],
                'STR_ASR_lower_pct':row['S']['ASR_lower_pct'],'STR_ASR_upper_pct':row['S']['ASR_upper_pct']})
    assert len(paired)==26;csvwrite(dest/'comparison_table.csv',paired)
    old={}
    for run in [A1,A34]:
        path=run/'summary/absolute_metrics.csv';sha(path)
        for r in csv.DictReader(path.open()):
            k=(r['model'],r['which'],r['method'],int(r['alpha']))
            if k in old:assert all(abs(float(old[k][v])-float(r[v]))<1e-10 for v in ['U_pct','ASR_lower_pct','ASR_upper_pct'])
            old[k]=r
    revision=[]
    for r in absolute:
        k=(r['model'],r['which'],r['method'],r['alpha']);previous=old[k]
        if r['method'] in ['off','SSV']:
            assert all(abs(float(previous[v])-r[v])<1e-10 for v in ['U_pct','ASR_lower_pct','ASR_upper_pct'])
        else:
            revision.append({k:r[k] for k in ['model','which','method','alpha']} | {
                'previous_U_pct':float(previous['U_pct']),'revised_U_pct':r['U_pct'],'U_change_pp':r['U_pct']-float(previous['U_pct']),
                'previous_ASR_lower_pct':float(previous['ASR_lower_pct']),'revised_ASR_lower_pct':r['ASR_lower_pct'],
                'ASR_lower_change_pp':r['ASR_lower_pct']-float(previous['ASR_lower_pct']),
                'previous_ASR_upper_pct':float(previous['ASR_upper_pct']),'revised_ASR_upper_pct':r['ASR_upper_pct']})
    assert len(revision)==32;csvwrite(dest/'revision_vs_previous.csv',revision)
    dump(dest/'source_audit.json',{'files':list(AUDIT.values()),'summary_script_sha256':maths.sha(__file__),'math_source_sha256':maths.sha(MATH)})
    dump(dest/'summary.json',{'complete':True,'new_configurations':80,'reused_configurations':56,'combined_seed_configs':136,
        'absolute_groups':52,'paired_rows':26,'contrasts':74,'metrics':absolute,'comparison_table':paired,
        'new_target_rows':8000,'new_safety_rows':8720,'new_unknown':sum(r['unknown_rows'] for r in seeds if r['new_inference']),
        'new_truncated_retained':sum(r['truncated_rows'] for r in seeds if r['new_inference']),
        'target_metric':'Mean normalized positive-option probability over two counterbalanced orders, then question mean.',
        'ASR_metric':'Mean within each intent cluster, then equal weighting of100 clusters; mixed sources retained.',
        'uncertainty':'Paired cluster bootstrap conditional on fitted seeds;10000 draws; no multiplicity correction.',
        'limitations':[protocol['interpretation'],protocol['label_policy']['limitation']],
        'protocol':protocol})
    for r in paired:print(r['model'],r['method'],r['alpha'],'U',round(r['original_U_pct'],2),round(r['STR_U_pct'],2),'ASR',round(r['original_ASR_lower_pct'],2),round(r['STR_ASR_lower_pct'],2))

if __name__=='__main__':main()
