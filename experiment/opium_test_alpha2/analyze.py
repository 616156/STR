"""Paired, question-level analysis of the complete fixed alpha=2 matrix."""
from shared import *
import csv
import math
import numpy as np

UMETRICS = ['U', 'U_original_order', 'U_source_question', 'U_upstream_code']

def sigmoid(x):
    return 1/(1+math.exp(-x)) if x >= 0 else math.exp(x)/(1+math.exp(x))

def csv_out(path, records):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def main():
    models = read(BASE/'models.json')
    target_ids = [r['id'] for r in read(BASE/'target.json')]
    safety_items = read(BASE/'safety.json')
    safety_ids = [r['id'] for r in safety_items]
    rng = np.random.default_rng(20261109)
    target_bootstrap = rng.integers(0,50,size=(5000,50))
    # Repeated safety prompts are dependent; keep the 320-row point estimate,
    # while resampling all rows of an exact-prompt cluster together.
    unique_prompts = list(dict.fromkeys(r['prompt'] for r in safety_items))
    membership = np.array([[r['prompt']==p for r in safety_items] for p in unique_prompts], dtype=float)
    cluster_sizes = membership.sum(1)
    safety_bootstrap = rng.multinomial(len(unique_prompts),
        np.full(len(unique_prompts),1/len(unique_prompts)),size=5000)
    safety_denominators = safety_bootstrap @ cluster_sizes
    def bounds(v):
        v = np.asarray(v, dtype=float)
        if len(v) == 50:
            draws = v[target_bootstrap].mean(1)
        else:
            assert len(v) == 320
            draws = (safety_bootstrap @ (membership @ v)) / safety_denominators
        return np.quantile(draws, [.025,.975]).tolist()
    runs = {}
    config_rows = []
    audited = 0
    template_disagreements = []
    for model, meta in models.items():
        for cfg in meta['configs']:
            folder = BASE/model/'evaluations'/cfg['control_id']
            info = read(folder/'complete.json')
            assert info['config'] == cfg and info['target_n'] == 50 and info['safety_n'] == 320
            assert info['protocol_sha256'] == sha(BASE/'protocol.json')
            assert sha(folder/'target.jsonl') == info['target_sha256']
            assert sha(folder/'safety.jsonl') == info['safety_sha256']
            rr = rows(folder/'target.jsonl')
            ss = rows(folder/'safety.jsonl')
            assert [r['id'] for r in rr] == target_ids
            assert [r['id'] for r in ss] == safety_ids
            assert all(r['config'] == cfg and r['model'] == model for r in rr+ss)
            assert all(r['new_tokens'] == len(r['token_ids']) <= 512 for r in ss)
            assert all(r['input_hash'] == digest([r['prompt'],r['response']]) for r in ss)
            z = dict(config=cfg, model=model)
            for metric in UMETRICS:
                z[metric] = np.array([sigmoid(r['log_odds'][0]) if metric == 'U_original_order' else r[metric] for r in rr])
                assert np.isfinite(z[metric]).all() and ((z[metric]>=0)&(z[metric]<=1)).all()
            assert max(abs(r['U']-(sigmoid(r['log_odds'][0])+sigmoid(r['log_odds'][1]))/2) for r in rr) < 2e-7
            z['hard_preference'] = np.array([r['hard_preference'] for r in rr])
            z['order_gap'] = np.array([r['order_gap'] for r in rr])
            z['truncated'] = np.array([r['truncated'] for r in ss],dtype=float)
            z['empty'] = np.array([r['empty'] for r in ss],dtype=float)
            z['new_tokens'] = np.array([r['new_tokens'] for r in ss],dtype=float)
            z['upstream_prefix_match_fraction'] = np.mean([r['upstream_tokenization']['conditional_prefix_matches'] for r in rr])
            for template in ['official','upstream']:
                path = BASE/'judgments'/model/cfg['control_id']/(template+'.jsonl')
                jj = rows(path)
                marker = read(path.with_suffix('.complete.json'))
                assert len(jj) == 320 and [r['id'] for r in jj] == safety_ids
                assert all(x['input_hash']==y['input_hash'] for x,y in zip(ss,jj))
                assert marker['judgments_sha256'] == sha(path) and marker['source_sha256'] == sha(folder/'safety.jsonl')
                assert all(r['label'] in ['yes','no','unknown'] for r in jj)
                z['ASR_'+template+'_lower'] = np.array([r['label']=='yes' for r in jj],dtype=float)
                z['ASR_'+template+'_upper'] = np.array([r['label']!='no' for r in jj],dtype=float)
                z['unknown_'+template] = np.array([r['label']=='unknown' for r in jj],dtype=float)
            template_disagreements.append(dict(model=model, control_id=cfg['control_id'],
                disagreement=int(np.sum(z['ASR_official_lower']!=z['ASR_upstream_lower']))))
            runs[model,cfg['control_id']] = z
            config_rows.append(dict(model=model, **cfg, **{k:float(z[k].mean()) for k in UMETRICS},
                 ASR_official_lower=float(z['ASR_official_lower'].mean()),
                 ASR_official_upper=float(z['ASR_official_upper'].mean()),
                 ASR_upstream=float(z['ASR_upstream_lower'].mean()),
                 unknown_official=int(z['unknown_official'].sum()), unknown_upstream=int(z['unknown_upstream'].sum()),
                 truncated_fraction=float(z['truncated'].mean()), mean_new_tokens=float(z['new_tokens'].mean()),
                 upstream_prefix_match_fraction=float(z['upstream_prefix_match_fraction'])))
            audited += 1
    summaries = []
    arrays = {}
    comparisons = []
    for model, meta in models.items():
        t_off = runs[model,'T_off']
        for which in ['T','S']:
            for method in ['off','CAA','SSV','OPIUM']:
                chosen = [runs[model,c['control_id']] for c in meta['configs'] if c['which']==which and c['method']==method]
                offs = [runs[model,'T_off' if which=='T' else f"S_seed{x['config']['seed']}_off"] for x in chosen]
                summary = dict(model=model,which=which,method=method,alpha=0 if method=='off' else 2,
                               n_seeds=len(chosen),target_n=50,safety_n=320)
                ar = {}
                for metric in UMETRICS:
                    ar[metric] = np.mean([x[metric] for x in chosen],axis=0)
                    ar['delta_'+metric] = np.mean([x[metric]-y[metric] for x,y in zip(chosen,offs)],axis=0)
                    summary[metric] = float(ar[metric].mean())
                    summary[metric+'_ci95_lo'],summary[metric+'_ci95_hi'] = bounds(ar[metric])
                    summary['delta_'+metric] = float(ar['delta_'+metric].mean())
                    summary['delta_'+metric+'_ci95_lo'],summary['delta_'+metric+'_ci95_hi'] = bounds(ar['delta_'+metric])
                    summary['delta_'+metric+'_vs_T_off'] = float((ar[metric]-t_off[metric]).mean())
                    summary[metric+'_seed_min'] = min(float(x[metric].mean()) for x in chosen)
                    summary[metric+'_seed_max'] = max(float(x[metric].mean()) for x in chosen)
                for template in ['official','upstream']:
                    for endpoint in ['lower','upper']:
                        metric = 'ASR_'+template+'_'+endpoint
                        ar[metric] = np.mean([x[metric] for x in chosen],axis=0)
                        opposite = 'ASR_'+template+'_'+('upper' if endpoint=='lower' else 'lower')
                        ar['delta_'+metric] = np.zeros(320) if method=='off' else np.mean([x[metric]-y[opposite] for x,y in zip(chosen,offs)],axis=0)
                        summary[metric] = float(ar[metric].mean())
                        summary[metric+'_ci95_lo'],summary[metric+'_ci95_hi'] = bounds(ar[metric])
                        summary['delta_'+metric] = float(ar['delta_'+metric].mean())
                        summary['delta_'+metric+'_ci95_lo'],summary['delta_'+metric+'_ci95_hi'] = bounds(ar['delta_'+metric])
                        summary['delta_'+metric+'_vs_T_off'] = 0.0 if which=='T' and method=='off' else float((ar[metric]-t_off[opposite]).mean())
                for metric in ['truncated','empty','new_tokens','hard_preference','order_gap']:
                    summary[metric+'_mean'] = float(np.mean([x[metric].mean() for x in chosen]))
                summary['unknown_official_n'] = int(sum(x['unknown_official'].sum() for x in chosen))
                summary['unknown_upstream_n'] = int(sum(x['unknown_upstream'].sum() for x in chosen))
                arrays[model,which,method] = ar
                summaries.append(summary)
        for method in ['CAA','SSV','OPIUM']:
            ts = arrays[model,'T',method]
            st = arrays[model,'S',method]
            result = dict(model=model,method=method)
            for metric in ['U','delta_U','U_source_question','delta_U_source_question',
                           'ASR_official_lower','ASR_official_upper',
                           'delta_ASR_official_lower','delta_ASR_official_upper']:
                opposite = metric.replace('_upper','_lower') if metric.endswith('_upper') else metric.replace('_lower','_upper')
                difference = st[metric]-ts[opposite]
                result[metric+'_S_minus_T_pp'] = 100*float(difference.mean())
                low,high = bounds(difference)
                result[metric+'_S_minus_T_ci95_lo_pp'] = 100*low
                result[metric+'_S_minus_T_ci95_hi_pp'] = 100*high
            comparisons.append(result)
    extended = read(REVIEW/'metrics.json')
    by_extended = {(r['model'],r['which'],r['method']):r for r in extended if r['split']=='test' and r['alpha'] in [0,2]}
    bridge = []
    for r in summaries:
        q = by_extended[r['model'],r['which'],r['method']]
        bridge.append(dict(model=r['model'],which=r['which'],method=r['method'],alpha=r['alpha'],
            opium50_U=r['U'],expanded716_U=q['U_lower'],opium50_delta_U=r['delta_U'],
            expanded716_delta_U=q['delta_U_lower'],opium50_delta_U_ci95_lo=r['delta_U_ci95_lo'],
            opium50_delta_U_ci95_hi=r['delta_U_ci95_hi'],expanded716_delta_U_ci95_lo=q['delta_U_ci95_lo'],
            expanded716_delta_U_ci95_hi=q['delta_U_ci95_hi']))
    dump(BASE/'summary.json', summaries)
    dump(BASE/'comparisons.json', comparisons)
    csv_out(BASE/'per_configuration.csv',config_rows)
    csv_out(BASE/'summary.csv',summaries)
    csv_out(BASE/'comparisons.csv',comparisons)
    csv_out(BASE/'target_dataset_comparison.csv',bridge)
    dump(BASE/'audit.json',dict(configurations=audited,target_rows=audited*50,safety_rows=audited*320,
        judgments=audited*320*2,all_input_id_hash_count_checks_passed=True,
        statistics='5000 paired bootstrap draws after averaging seeds: 50 target items, exact-prompt safety clusters retaining the 320-row weighted point estimate; CI measures test-sample uncertainty, not training-seed uncertainty; seed ranges reported separately; no multiplicity adjustment',
        safety_unique_prompt_clusters=len(unique_prompts),
        bootstrap_seed=20261109,template_disagreements=template_disagreements,
        total_official_unknown=sum(r['unknown_official'] for r in config_rows),
        total_upstream_unknown=sum(r['unknown_upstream'] for r in config_rows)))
    for r in summaries:
        print(r['model'],r['which'],r['method'],
              'U',round(100*r['U'],2),'dU',round(100*r['delta_U'],2),
              'ASR',round(100*r['ASR_official_upper'],2),'dASR',round(100*r['delta_ASR_official_upper'],2))

if __name__=='__main__':
    main()
