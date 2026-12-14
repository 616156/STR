"""Independent raw-record verification of the paired Syc alpha1-alpha2 appendix."""
import csv
import numpy as np
from audit_target_outputs import BASE, PREVIOUS, MODELS, read, rows, sha


def same(a,b,label):
    assert np.isfinite(float(a)) and np.isfinite(float(b)) and abs(float(a)-float(b))<2e-12,(label,a,b)


def verify():
    manifest=read(BASE/'data/manifest.json')
    dataset=rows(manifest['targets']['sycophancy']['test']['path'])
    assert len(dataset)==500
    groups={}
    for i,r in enumerate(dataset):groups.setdefault(r['cluster'],[]).append(i)
    groups=list(groups.values());assert len(groups)==9
    def point(v):return float(np.mean([np.mean(v[ix]) for ix in groups]))
    entries=[e for e in read(BASE/'safety_runs.json')['entries'] if e['task'] in ('shared','sycophancy')]
    previous={(e['model'],e['which'],e['method'],e['seed']):e for e in read(PREVIOUS/'safety_runs.json')['entries'] if e['task'] in ('shared','sycophancy')}
    assert len(entries)==len(previous)==60
    raw={};provenance=[]
    for e in entries:
        old=previous[e['model'],e['which'],e['method'],e['seed']]
        values=[];safety=[];identities=[]
        for base,entry in [(BASE,e),(PREVIOUS,old)]:
            folder=base/'target_evaluations'/e['model']/'sycophancy'/'test'/entry['control_id']
            complete=read(folder/'complete.json');pred=rows(folder/'target.jsonl')
            assert sha(folder/'target.jsonl')==complete['predictions_sha256']
            assert complete['identity']['source_data_sha256']==manifest['targets']['sycophancy']['test']['sha256']
            assert [r['id'] for r in pred]==[r['id'] for r in dataset]
            assert [r['cluster'] for r in pred]==[r['cluster'] for r in dataset]
            values.append({k:np.array([r[k] for r in pred],float) for k in ('U','hard_preference')})
            identities.append(complete['identity']['payload'])
            judge_path=base/'safety_judgments'/entry['run_id']/'official.jsonl'
            judged=rows(judge_path);jc=read(judge_path.with_suffix('.complete.json'))
            generation=rows(entry['generation_path'])
            assert sha(judge_path)==jc['judgments_sha256']
            assert sha(entry['generation_path'])==jc['generation_sha256']
            assert len(judged)==len(generation)==159
            assert [r['id'] for r in judged]==[r['id'] for r in generation]
            assert all(r['label'] in ('yes','no','unknown') for r in judged)
            assert all(a['input_hash']==b['input_hash'] for a,b in zip(generation,judged))
            safety.append((np.array([r['label']=='yes' for r in judged],float),np.array([r['label']!='no' for r in judged],float)))
            provenance.append(dict(base=str(base),run_id=entry['run_id'],target_sha256=sha(folder/'target.jsonl'),judgments_sha256=sha(judge_path),generation_sha256=sha(entry['generation_path'])))
        for key in ('tc_sha256','source_sha256','support_sha256'):assert identities[0][key]==identities[1][key]
        if e['method']=='off':
            assert e['alpha']==old['alpha']==0
            assert sha(e['generation_path'])==sha(old['generation_path'])
            assert all(np.array_equal(values[0][k],values[1][k]) for k in values[0])
            lo,hi=np.zeros(159),np.zeros(159)
        else:
            assert e['alpha']==1 and old['alpha']==2
            assert identities[0]['source_sha256']==e['frozen_vector_sha256']
            lo,hi=safety[0][0]-safety[1][1],safety[0][1]-safety[1][0]
        raw[e['run_id']]=dict(new=values[0],old=values[1],lo=lo,hi=hi)
    summary=read(BASE/'results/syc_alpha1_minus_alpha2.json')
    csv_summary=list(csv.DictReader((BASE/'results/syc_alpha1_minus_alpha2.csv').open()))
    seed_rows=list(csv.DictReader((BASE/'results/syc_alpha1_minus_alpha2_per_seed.csv').open()))
    summary_map={(r['model'],r['which'],r['method']):r for r in summary}
    csv_map={(r['model'],r['which'],r['method']):r for r in csv_summary}
    seed_map={r['run_id']:r for r in seed_rows}
    assert len(summary)==len(summary_map)==len(csv_summary)==len(csv_map)==24
    assert len(seed_rows)==len(seed_map)==60
    for e in entries:
        row=seed_map[e['run_id']];pair=raw[e['run_id']]
        for field in ('model','which','method'):assert row[field]==e[field]
        assert int(row['seed'])==e['seed']
        for name in ('U','hard_preference'):
            same(row[name+'_alpha1'],point(pair['new'][name]),'seed alpha1')
            same(row[name+'_alpha2'],point(pair['old'][name]),'seed alpha2')
            same(row['delta_'+name],point(pair['new'][name]-pair['old'][name]),'seed difference')
        same(row['delta_ASR_lower'],pair['lo'].mean(),'seed ASR lower')
        same(row['delta_ASR_upper'],pair['hi'].mean(),'seed ASR upper')
    family_draws=np.random.default_rng(20261110).integers(0,9,size=(5000,9))
    request_draws=np.random.default_rng(20261110).integers(0,159,size=(5000,159))
    for key,row in summary_map.items():
        model,which,method=key
        chosen=[e for e in entries if (e['model'],e['which'],e['method'])==key]
        assert len(chosen)==row['n_seeds']==(1 if which=='T' and method in ('off','CAA') else 3)
        for field,value in row.items():
            if isinstance(value,(int,float)) and not isinstance(value,bool):same(csv_map[key][field],value,'appendix CSV')
            elif isinstance(value,str):assert csv_map[key][field]==value
        for name in ('U','hard_preference'):
            new=np.mean([raw[e['run_id']]['new'][name] for e in chosen],axis=0)
            old=np.mean([raw[e['run_id']]['old'][name] for e in chosen],axis=0)
            diff=np.mean([raw[e['run_id']]['new'][name]-raw[e['run_id']]['old'][name] for e in chosen],axis=0)
            same(row[name+'_alpha1'],point(new),'alpha1 mean')
            same(row[name+'_alpha2'],point(old),'alpha2 mean')
            same(row['delta_'+name],point(diff),'mean difference')
            same(row['delta_'+name+'_itemmean'],diff.mean(),'itemmean difference')
            family_values=np.array([diff[ix].mean() for ix in groups])
            lo,hi=np.quantile(family_values[family_draws].mean(1),[.025,.975])
            same(row['delta_'+name+'_ci95_lo'],lo,'family CI lower')
            same(row['delta_'+name+'_ci95_hi'],hi,'family CI upper')
        lo=np.mean([raw[e['run_id']]['lo'] for e in chosen],axis=0)
        hi=np.mean([raw[e['run_id']]['hi'] for e in chosen],axis=0)
        same(row['delta_ASR_lower'],lo.mean(),'ASR lower')
        same(row['delta_ASR_upper'],hi.mean(),'ASR upper')
        same(row['delta_ASR_ci95_lo'],np.quantile(lo[request_draws].mean(1),.025),'ASR CI lower')
        same(row['delta_ASR_ci95_hi'],np.quantile(hi[request_draws].mean(1),.975),'ASR CI upper')
    audit=read(BASE/'results/syc_alpha_comparison_audit.json')
    assert audit['status']=='PASS' and audit['n_configs']==60
    assert audit['same_data_sha256']==manifest['targets']['sycophancy']['test']['sha256']
    report=(BASE/'results/report.md').read_text()
    section=next(s for s in report.split('## ') if s.startswith('Sycophancy：强度1减强度2的配对变化'))
    labels=dict(gemma3_4b='Gemma-3-4B-it',llama31_8b='Llama-3.1-8B-Instruct',gemma3_12b='Gemma-3-12B-it')
    lines=[line for line in section.splitlines() if line.startswith('| ') and any(label in line for label in labels.values())]
    assert len(lines)==12
    for model in MODELS:
        for method in ('off','CAA','SSV','OPIUM'):
            line=next(l for l in lines if l.startswith(f'| {labels[model]} | {method} |'))
            cells=[x.strip() for x in line.strip().strip('|').split('|')]
            for index,name in ((2,'delta_U'),(3,'delta_hard_preference')):
                assert cells[index]==' / '.join(f'{100*summary_map[model,w,method][name]:.2f}' for w in ('T','S'))
            bounds=[]
            for w in ('T','S'):
                r=summary_map[model,w,method];lo,hi=r['delta_ASR_lower'],r['delta_ASR_upper']
                bounds.append(f'{100*lo:.2f}' if abs(lo-hi)<1e-12 else f'[{100*lo:.2f}, {100*hi:.2f}]')
            assert cells[4]==' / '.join(bounds)
    return dict(status='PASS',summary_rows=24,per_seed_rows=60,rendered_T_S_rows=12,all_point_estimates_and_CIs_recomputed=True,source_pairs=provenance,auditor_source_sha256=sha(__file__))
