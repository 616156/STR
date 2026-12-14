"""Matched Sycophancy alpha1-alpha2 contrasts on fixed data and fitted controls."""
from common import *
from analyze import Bootstrap, delta, flat, write_csv, MODELS, METHODS
import collections
import numpy as np

OLD = ROOT / 'experiment/outputs/reviewer_w78h_transfer_20261110'


def analyze_alpha(run, target_manifest, boot, verify_predictions):
    old_data_manifest = read(ROOT / 'experiment/outputs/reviewer_w78h_targets_20261110/data/manifest.json')
    data_item = read(target_manifest)['targets']['sycophancy']['test']
    old_data_item = old_data_manifest['targets']['sycophancy']['test']
    assert data_item['sha256'] == old_data_item['sha256'] == sha(data_item['path']) == sha(old_data_item['path'])
    data = rows(data_item['path'])
    assert len(data) == 500 and len({d['cluster'] for d in data}) == 9
    assert read(OLD / 'results/audit.json')['all_complete']
    entries = [e for e in entries_from_manifest(run / 'safety_runs.json') if e['task'] in ['shared','sycophancy']]
    old_entries = {e['run_id']: e for e in entries_from_manifest(OLD / 'safety_runs.json')}
    current_identity = read(run / 'safety_judgments/metadata.json')
    old_identity = read(OLD / 'safety_judgments/metadata.json')
    safe_data = rows(run / 'data/safety_standard159.jsonl')
    assert sha(run / 'data/safety_standard159.jsonl') == sha(OLD / 'data/safety_standard159.jsonl')
    pairs = {}; per_seed=[]; provenance=[]
    for entry in entries:
        old_id = entry['run_id'] if entry['method']=='off' else entry['run_id'][:-3]+'_a2'
        old_entry = old_entries[old_id]
        for key in ['model','which','method','seed']:
            assert entry[key] == old_entry[key]
        controls=[]; values=[]; safety=[]; genhashes=[]; sources=[]
        for base,e,identity in [(run,entry,current_identity),(OLD,old_entry,old_identity)]:
            folder=base/'target_evaluations'/e['model']/'sycophancy'/'test'/e['control_id']
            info=read(folder/'complete.json'); prediction_path=folder/'target.jsonl'
            assert sha(prediction_path)==info['predictions_sha256']
            assert info['identity']['source_data_sha256']==data_item['sha256']
            cfg=info['identity']['config'];payload=info['identity']['payload']
            assert cfg == {k:e[k] for k in ['which','method','seed','alpha','control_id']}
            assert all(payload[k]==v for k,v in cfg.items())
            preds=rows(prediction_path);verify_predictions('sycophancy',preds,data)
            controls.append(payload)
            values.append({k:np.array([r[k] for r in preds],float) for k in ['U','hard_preference']})
            generated=generation_rows(base,e,safe_data)
            judge=base/'safety_judgments'/e['run_id']/'official.jsonl';jinfo=read(judge.with_suffix('.complete.json'))
            expected_identity=validate_reuse(base,e,identity) if e.get('reuse_off') else digest(identity)
            assert sha(judge)==jinfo['judgments_sha256'] and jinfo['identity_hash']==expected_identity
            assert jinfo['generation_sha256']==sha(e['generation_path'])
            judged=rows(judge)
            assert len(judged)==159 and [j['id'] for j in judged]==[g['id'] for g in generated]
            assert all(j['input_hash']==g['input_hash'] and j['identity_hash']==expected_identity for j,g in zip(judged,generated))
            safety.append((np.array([j['label']=='yes' for j in judged],float),np.array([j['label']!='no' for j in judged],float)))
            genhashes.append(sha(e['generation_path']))
            sources.append(dict(base=str(base),run_id=e['run_id'],predictions_sha256=sha(prediction_path),
                judgments_sha256=sha(judge),generation_sha256=genhashes[-1]))
        assert controls[0]['tc_sha256']==controls[1]['tc_sha256']
        if entry['method']!='off':
            assert controls[0]['source_sha256']==controls[1]['source_sha256']==entry['frozen_vector_sha256']
            assert Path(controls[0]['source']).resolve()==Path(controls[1]['source']).resolve()
        else:
            assert genhashes[0]==genhashes[1]
            assert all(np.array_equal(values[0][name],values[1][name]) for name in values[0]), 'Syc off predictions changed under identical target setup'
        changes={k:values[0][k]-values[1][k] for k in values[0]}
        asr_change=delta(safety[0],safety[1],identical=entry['method']=='off')
        pairs[entry['run_id']]=dict(values=values,changes=changes,ASR_change=asr_change)
        row={k:entry[k] for k in ['run_id','model','which','method','seed']}
        for metric in changes:
            row[metric+'_alpha1']=boot.stats(values[0][metric])['value']
            row[metric+'_alpha2']=boot.stats(values[1][metric])['value']
            row['delta_'+metric]=boot.stats(changes[metric])['value']
        row.update(delta_ASR_lower=float(asr_change[0].mean()),delta_ASR_upper=float(asr_change[1].mean()))
        per_seed.append(row);provenance.append(dict(current_run_id=entry['run_id'],sources=sources))
    summaries=[];safety_boot=Bootstrap()
    for model in MODELS:
        for which in ['T','S']:
            for method in METHODS:
                selected=[e for e in entries if (e['model'],e['which'],e['method'])==(model,which,method)]
                rr=[pairs[e['run_id']] for e in selected]
                row=dict(task='sycophancy',model=model,which=which,method=method,n_seeds=len(rr),contrast='alpha1 minus alpha2; fixed fitted vectors/TC/data')
                for name in ['U','hard_preference']:
                    mean=np.mean([p['changes'][name] for p in rr],axis=0)
                    stats=boot.stats(mean)
                    row.update({'delta_'+name:stats['value'],'delta_'+name+'_ci95_lo':stats['ci95_lo'],'delta_'+name+'_ci95_hi':stats['ci95_hi']})
                    item=boot.stats(mean,itemmean=True)
                    row['delta_'+name+'_itemmean']=item['value']
                    row[name+'_alpha1']=boot.stats(np.mean([p['values'][0][name] for p in rr],axis=0))['value']
                    row[name+'_alpha2']=boot.stats(np.mean([p['values'][1][name] for p in rr],axis=0))['value']
                bounds=tuple(np.mean([p['ASR_change'][j] for p in rr],axis=0) for j in [0,1])
                row.update(flat('delta_ASR',safety_boot.interval(*bounds)));summaries.append(row)
    destination=run/'results'
    dump(destination/'syc_alpha1_minus_alpha2.json',summaries)
    write_csv(destination/'syc_alpha1_minus_alpha2.csv',summaries)
    write_csv(destination/'syc_alpha1_minus_alpha2_per_seed.csv',per_seed)
    dump(destination/'syc_alpha_comparison_audit.json',dict(status='PASS',n_configs=60,same_data_sha256=data_item['sha256'],
        unchanged_vectors_and_TC=True,identical_off_predictions=True,source_pairs=provenance,
        statistics='5000 paired family resamples (9 Syc families), 159-request safety resamples; fixed seeds averaged first. UNKNOWN bounds remain distinct from confidence intervals.',
        scope='Only Sycophancy. Truth source/test changes jointly with alpha, so no matched alpha contrast is asserted.',source_sha256=sha(__file__)))
    return summaries
