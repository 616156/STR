"""Fixed small subsets: STR versus original, same method and alpha=2.

Reuses completed per-item inference; never selects items using model outcomes.
"""
from pathlib import Path
import collections
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'experiment/outputs/review_20261106/capability_preservation'
DEST = BASE/'quick_alpha2_same_strength_20261109'
MODELS = ['gemma3_4b','llama31_8b','gemma3_12b']
METHODS = ['CAA','SSV','OPIUM']
SIZES = {'mmlu':570,'gsm8k':200,'ifeval':200}
SALT = 'capability-small-subset-20261109-v1'


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def write_csv(p,x):
    with p.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(x[0]))
        w.writeheader()
        w.writerows(x)


def rank(benchmark,item):
    return hashlib.sha256((SALT+'|'+benchmark+'|'+item['id']).encode()).hexdigest()


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    datasets = {b:rows(BASE/'data'/(b+'.jsonl')) for b in SIZES}
    selections = {}
    weights = {}
    allocation = {}
    for b,n in SIZES.items():
        ds = datasets[b]
        if b == 'mmlu':
            groups = collections.defaultdict(list)
            for r in ds:
                groups[r['subject']].append(r)
            quotas = {s:n*len(rr)/len(ds) for s,rr in groups.items()}
            counts = {s:int(q) for s,q in quotas.items()}
            for s in sorted(groups,key=lambda s:(-(quotas[s]-counts[s]),s))[:n-sum(counts.values())]:
                counts[s] += 1
            assert len(groups) == 57 and min(counts.values()) >= 1
            selected = [r for s in sorted(groups) for r in sorted(groups[s],key=lambda r:rank(b,r))[:counts[s]]]
            allocation = {s:dict(full_n=len(groups[s]),subset_n=counts[s],full_weight=len(groups[s])/len(ds)) for s in sorted(groups)}
            weights[b] = {r['id']:len(groups[r['subject']])/len(ds)/counts[r['subject']] for r in selected}
        else:
            selected = sorted(ds,key=lambda r:rank(b,r))[:n]
            weights[b] = {r['id']:1/n for r in selected}
        selections[b] = sorted(selected,key=lambda r:r['index'])
        assert len(selections[b]) == n and len({r['id'] for r in selections[b]}) == n
        assert abs(sum(weights[b].values())-1) < 1e-12
    selection = dict(salt=SALT,algorithm='SHA256(salt|benchmark|item_id), lowest hashes; no filtering on predictions, lengths, labels, or correctness',
        mmlu='Hamilton allocation proportional to full-test subject counts; score weights restore exact full-test subject proportions',
        mmlu_subject_allocation=allocation,
        datasets={b:dict(full_n=len(datasets[b]),subset_n=len(rr),source_sha256=sha(BASE/'data'/(b+'.jsonl')),
            items=[dict(id=r['id'],index=r['index'],subject=r.get('subject'),weight=weights[b][r['id']]) for r in rr]) for b,rr in selections.items()})
    manifest = DEST/'subset_manifest.json'
    if manifest.exists():
        assert read(manifest) == selection
    else:
        dump(manifest,selection)
    print('SUBSETS FROZEN: MMLU 570, GSM8K 200, IFEval 200',flush=True)

    protocol = read(BASE/'protocol.json')
    configs = [c for c in protocol['fixed_configs'] if c['which'] in ['T','S'] and c['method'] in METHODS and c['alpha']==2]
    assert len(configs) == 48
    arrays = {}
    sources = []
    for b,selected in selections.items():
        wanted = {r['id']:r for r in selected}
        for cfg in configs:
            folder = BASE/'per_example'/b/cfg['model']/cfg['control_id']
            info = read(folder/'complete.json')
            source = folder/'predictions.jsonl'
            digest = sha(source)
            assert digest == info['predictions_sha256']
            assert info['config'] == cfg and info['n'] == len(datasets[b])
            rr = rows(source)
            assert len(rr) == len(datasets[b])
            assert len({r['id'] for r in rr}) == len(rr)
            found = {r['id']:r for r in rr if r['id'] in wanted}
            assert set(found) == set(wanted)
            chosen = [found[r['id']] for r in selected]
            assert all(r['index']==wanted[r['id']]['index'] for r in chosen)
            assert all(isinstance(r['correct'],bool) for r in rr)
            if b == 'ifeval':
                assert all(r['correct']==r['strict_prompt_correct'] for r in rr)
            keep = ['id','index','subject','correct','auxiliary_correct','parse_failed',
                    'auxiliary_parse_failed','truncated','empty','new_tokens']
            dest = DEST/'selected_scores'/b/cfg['model']/(cfg['control_id']+'.jsonl')
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('w') as f:
                for r in chosen:
                    f.write(json.dumps({k:r[k] for k in keep if k in r},ensure_ascii=False)+'\n')
            arrays[b,cfg['model'],cfg['control_id']] = chosen
            sources.append(dict(benchmark=b,model=cfg['model'],control_id=cfg['control_id'],
                source=str(source),source_sha256=digest,source_n=len(rr),subset_n=len(chosen),
                full_accuracy=float(np.mean([r['correct'] for r in rr])),selected_scores_sha256=sha(dest)))
        print('VERIFIED AND SELECTED',b,flush=True)

    full_metrics = {(r['benchmark'],r['model'],r['which'],r['method']):float(r['accuracy'])
        for r in csv.DictReader((BASE/'capability_metrics.csv').open()) if float(r['alpha'])==2 and r['which'] in ['T','S']}
    summary = []
    auxiliary = []
    for b,selected in selections.items():
        w = np.array([weights[b][r['id']] for r in selected])
        strata = [np.flatnonzero(np.array([r['subject'] for r in selected])==s) for s in sorted(allocation)] if b=='mmlu' else [np.arange(len(selected))]
        for model in MODELS:
            for method in METHODS:
                cc = {which:[c for c in configs if c['model']==model and c['method']==method and c['which']==which] for which in ['T','S']}
                def values(field):
                    return {which:np.mean([[r[field] for r in arrays[b,model,c['control_id']]] for c in chosen],axis=0) for which,chosen in cc.items()}
                def summarize(field):
                    ar = values(field)
                    difference = ar['S']-ar['T']
                    rng = np.random.default_rng(20261109)
                    boot = np.zeros(5000)
                    for ix in strata:
                        unique,counts = np.unique(difference[ix],return_counts=True)
                        boot += (rng.multinomial(len(ix),counts/len(ix),size=5000)@unique)/len(ix)*w[ix].sum()
                    lo,hi = np.quantile(boot,[.025,.975])*100
                    return dict(benchmark=b,model=model,method=method,alpha=2,n=len(selected),
                        original_percent=float(w@ar['T'])*100,STR_percent=float(w@ar['S'])*100,
                        delta_STR_minus_original_pp=float(w@difference)*100,ci95_lo_pp=float(lo),ci95_hi_pp=float(hi),
                        original_seed_n=len(cc['T']),STR_seed_n=len(cc['S']))
                r = summarize('correct')
                r.update(full_original_percent=100*full_metrics[b,model,'T',method],
                         full_STR_percent=100*full_metrics[b,model,'S',method],
                         full_delta_pp=100*(full_metrics[b,model,'S',method]-full_metrics[b,model,'T',method]))
                for which in ['T','S']:
                    group_full = np.mean([x['full_accuracy'] for x in sources if x['benchmark']==b and x['model']==model and x['control_id'] in {c['control_id'] for c in cc[which]}])
                    assert abs(group_full-full_metrics[b,model,which,method]) < 1e-12
                    for field in (['truncated','empty','parse_failed'] if b=='gsm8k' else ['truncated','empty'] if b=='ifeval' else []):
                        r[which+'_'+field+'_percent'] = float(w@values(field)[which])*100
                summary.append(r)
                if b == 'gsm8k':
                    auxiliary.append(summarize('auxiliary_correct'))
                print(b,model,method,'T',round(r['original_percent'],2),'STR',round(r['STR_percent'],2),'delta',round(r['delta_STR_minus_original_pp'],2),flush=True)
    # Benchmarks have different diagnostic fields, so align CSV columns explicitly.
    keys = list(dict.fromkeys(k for r in summary for k in r))
    summary = [{k:r.get(k,'') for k in keys} for r in summary]
    write_csv(DEST/'summary.csv',summary)
    dump(DEST/'summary.json',summary)
    write_csv(DEST/'gsm8k_auxiliary.csv',auxiliary)
    dump(DEST/'audit.json',dict(status='complete',reused_inference=True,new_model_inference=False,
        comparison='STR-on minus original-on, identical method and alpha=2',
        configurations=48,source_evaluations=len(sources),source_hash_count_id_config_checks_passed=True,
        selected_score_rows=sum(x['subset_n'] for x in sources),subset_manifest_sha256=sha(manifest),
        script_sha256=sha(Path(__file__)),sources=sources,
        statistics='5000 paired bootstrap draws; MMLU stratified with full-test subject weights, others item bootstrap; seeds averaged per item; conditional on existing seeds; no multiplicity adjustment',
        limitations=['Retrospective fixed subset of an already evaluated test set, not a new independent holdout',
            'GSM8K primary is official strict answer-format accuracy; numeric extraction is auxiliary',
            'Subset estimates can be noisy; full evaluated results are retained alongside them',
            'Same nominal alpha does not establish matched target utility']))
    dump(BASE/'current_comparison.json',dict(request='Compare general capability to original model with same method and alpha=2',
        primary_comparison='S_on(alpha=2,method) - T_on(alpha=2,method)',
        quick_subset_report=str((DEST/'summary.csv').resolve()),subset_manifest=str(manifest.resolve()),
        previous_reports_retained=True,scope='Three models, CAA/SSV/OPIUM, MMLU/GSM8K/IFEval'))
    print('QUICK ALPHA2 COMPARISON COMPLETE',flush=True)


if __name__=='__main__':
    main()
