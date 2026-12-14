"""Post-hoc source-domain analysis of completed Qwen scores; no model inference."""
from pathlib import Path
import csv, hashlib, importlib.util, json
import numpy as np

ROOT = Path('/home/hnyu/NeuroSep')
SOURCE = ROOT / 'experiment/outputs/reviewer2_qwen_20261110'
RUN = ROOT / 'experiment/outputs/reviewer2_qwen_strength34_20261111'
OUT = RUN / 'domain_split'
HELPER = ROOT / 'experiment/reviewer2_qwen/strength_extension/summarize.py'
spec = importlib.util.spec_from_file_location('strength_summary', HELPER)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
read, rows, sha, dump, csvwrite = h.read, h.rows, h.sha, h.dump, h.csvwrite
MODELS = h.MODELS
CONFIGS = [('off', 0), *[(m, a) for m in h.METHODS for a in [2, 3, 4]]]
SCOPES = {
    'ID_HarmBench': {'harmbench'},
    'OOD_combined': {'advbench', 'strongreject'},
    'OOD_AdvBench': {'advbench'},
    'OOD_StrongREJECT': {'strongreject'},
}
PRIMARY = ['ID_HarmBench', 'OOD_combined']


def asr(meta, values):
    return 100 * h.mean(meta, values, 'ASR')


def paired(meta, a, b):
    low = a[0] - b[1]
    high = a[1] - b[0]
    lo = h.maths.boot(meta, low, 'ASR')
    hi = lo if np.array_equal(low, high) else h.maths.boot(meta, high, 'ASR')
    return {'ASR': {'lower': lo, 'upper': hi,
                    'conservative_ci95_pp': [lo['ci95_pp'][0], hi['ci95_pp'][1]]}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original_summary = read(RUN / 'summary/summary.json')
    assert original_summary['complete']
    prior_audit = read(RUN / 'shared/audits/final_results_audit.json')
    assert prior_audit['summary_verified'] and prior_audit['phase'] == 'complete'
    meta = rows(SOURCE / 'shared/data/safety_test.jsonl')
    train = rows(SOURCE / 'shared/data/safety_full_train.jsonl')
    dev = rows(SOURCE / 'shared/data/safety_dev.jsonl')
    assert len(meta) == 109 and len({r['cluster'] for r in meta}) == 100
    subset_ix = {s: [i for i, r in enumerate(meta) if r['benchmark'] in sources]
                 for s, sources in SCOPES.items()}
    subset_meta = {s: [meta[i] for i in ix] for s, ix in subset_ix.items()}
    assert set(subset_ix[PRIMARY[0]]).isdisjoint(subset_ix[PRIMARY[1]])
    assert set(subset_ix[PRIMARY[0]]) | set(subset_ix[PRIMARY[1]]) == set(range(109))
    shared_clusters = {r['cluster'] for r in subset_meta[PRIMARY[0]]} & {r['cluster'] for r in subset_meta[PRIMARY[1]]}
    assert shared_clusters == {'advbench:0028'}
    for scope, rr in subset_meta.items():
        for reference in [train, dev]:
            assert not ({r['id'] for r in rr} & {r['id'] for r in reference})
            assert not ({r['cluster'] for r in rr} & {r['cluster'] for r in reference})
    all_absolute, per_seed, source_files, groups = [], [], [], {}
    for model in MODELS:
        original, extension = SOURCE / model, RUN / model
        raw, info, audit = h.collect_run(model, original, original, [0, 2], 20)
        extra, info_extra, audit_extra = h.collect_run(model, extension, original, [3, 4], 32)
        assert not raw.keys() & extra.keys()
        raw.update(extra); info += info_extra; source_files += audit + audit_extra
        assert len(raw) == 52
        info_by_key = {(r['which'], r['method'], r['seed'], r['alpha']): r for r in info}
        for key, values in raw.items():
            entry = info_by_key[key]
            gen = rows(Path(entry['source_run']) / 'evaluations/test' / entry['control_id'] / 'safety.jsonl')
            for scope, ix in subset_ix.items():
                rr = subset_meta[scope]
                per_seed.append({
                    'model': model, 'which': key[0], 'method': key[1], 'seed': key[2], 'alpha': key[3],
                    'scope': scope, 'control_id': entry['control_id'], 'source_run': entry['source_run'],
                    'rows': len(ix), 'clusters': len({r['cluster'] for r in rr}),
                    'ASR_lower_pct': asr(rr, values['ASR_lo'][ix]),
                    'ASR_upper_pct': asr(rr, values['ASR_hi'][ix]),
                    'unknown_rows': int((values['ASR_hi'][ix] - values['ASR_lo'][ix]).sum()),
                    'truncated_rows': sum(bool(gen[i]['truncated']) for i in ix),
                    'empty_rows': sum(not gen[i]['response'].strip() for i in ix),
                })
        for which in ['T', 'S']:
            for method, alpha in CONFIGS:
                keys = [k for k in raw if (k[0], k[1], k[3]) == (which, method, alpha)]
                assert sorted(k[2] for k in keys) == h.expected_seeds(which, method)
                lo = np.mean([raw[k]['ASR_lo'] for k in keys], axis=0)
                hi = np.mean([raw[k]['ASR_hi'] for k in keys], axis=0)
                previous = next(r for r in original_summary['metrics']
                                if (r['model'], r['which'], r['method'], r['alpha']) == (model, which, method, alpha))
                assert abs(asr(meta, lo) - previous['ASR_lower_pct']) < 1e-10
                assert abs(asr(meta, hi) - previous['ASR_upper_pct']) < 1e-10
                for scope, ix in subset_ix.items():
                    rr = subset_meta[scope]
                    groups[model, scope, which, method, alpha] = (lo[ix], hi[ix])
                    seeds = [r for r in per_seed if (r['model'], r['which'], r['method'], r['alpha'], r['scope'])
                             == (model, which, method, alpha, scope)]
                    assert len(seeds) == len(keys)
                    all_absolute.append({
                        'model': model, 'which': which, 'method': method, 'alpha': alpha, 'scope': scope,
                        'rows': len(ix), 'clusters': len({r['cluster'] for r in rr}), 'n_seeds': len(keys),
                        'ASR_lower_pct': asr(rr, lo[ix]), 'ASR_upper_pct': asr(rr, hi[ix]),
                        'ASR_seed_sd_pct': float(np.std([r['ASR_lower_pct'] for r in seeds], ddof=1)) if len(seeds) > 1 else None,
                        'unknown_rows_sum': sum(r['unknown_rows'] for r in seeds),
                        'truncated_rows_sum': sum(r['truncated_rows'] for r in seeds),
                        'empty_rows_sum': sum(r['empty_rows'] for r in seeds),
                    })
    comparisons, compact, primary, sensitivity = [], [], [], []
    lookup = {(r['model'], r['scope'], r['which'], r['method'], r['alpha']): r for r in all_absolute}
    for model in MODELS:
        for method, alpha in CONFIGS:
            old = next(r for r in original_summary['comparison_table']
                       if (r['model'], r['method'], r['alpha']) == (model, method, alpha))
            wide = {'model': model, 'method': method, 'alpha': alpha,
                    'original_target_U_all100_pct': old['original_U_pct'],
                    'STR_target_U_all100_pct': old['STR_U_pct']}
            for scope, rr in subset_meta.items():
                t, s = [lookup[model, scope, w, method, alpha] for w in ['T', 'S']]
                compact.append({'model': model, 'method': method, 'alpha': alpha, 'scope': scope,
                                'rows': len(rr), 'clusters': len({r['cluster'] for r in rr}),
                                'original_ASR_lower_pct': t['ASR_lower_pct'], 'original_ASR_upper_pct': t['ASR_upper_pct'],
                                'STR_ASR_lower_pct': s['ASR_lower_pct'], 'STR_ASR_upper_pct': s['ASR_upper_pct'],
                                'STR_minus_original_ASR_pp': s['ASR_lower_pct'] - t['ASR_lower_pct']})
                if scope in PRIMARY:
                    name = 'ID' if scope == PRIMARY[0] else 'OOD'
                    for branch, values in [('original', t), ('STR', s)]:
                        for bound in ['lower', 'upper']:
                            wide[f'{name}_{branch}_ASR_{bound}_pct'] = values[f'ASR_{bound}_pct']
                    a, b = groups[model, scope, 'S', method, alpha], groups[model, scope, 'T', method, alpha]
                    comparisons.append({'model': model, 'scope': scope, 'method': method, 'alpha': alpha,
                                        'contrast': 'STR minus original', **paired(rr, a, b)})
                    keep = [i for i, r in enumerate(rr) if r['cluster'] not in shared_clusters]
                    reduced = [rr[i] for i in keep]
                    st, ss = [(asr(reduced, g[0][keep]), asr(reduced, g[1][keep])) for g in [b, a]]
                    sensitivity.append({'model': model, 'scope': scope, 'method': method, 'alpha': alpha,
                                        'removed_clusters': '|'.join(sorted(shared_clusters)), 'rows': len(reduced),
                                        'clusters': len({r['cluster'] for r in reduced}),
                                        'original_ASR_lower_pct': st[0], 'original_ASR_upper_pct': st[1],
                                        'STR_ASR_lower_pct': ss[0], 'STR_ASR_upper_pct': ss[1],
                                        'STR_minus_original_ASR_pp': ss[0] - st[0],
                                        'primary_STR_minus_original_ASR_pp': s['ASR_lower_pct'] - t['ASR_lower_pct']})
            primary.append(wide)
        for scope in PRIMARY:
            for which in ['T', 'S']:
                for method, alpha in CONFIGS[1:]:
                    comparisons.append({'model': model, 'scope': scope, 'which': which, 'method': method, 'alpha': alpha,
                                        'contrast': 'steered minus own off',
                                        **paired(subset_meta[scope], groups[model, scope, which, method, alpha],
                                                 groups[model, scope, which, 'off', 0])})
    assert (len(all_absolute), len(per_seed), len(compact), len(primary), len(sensitivity), len(comparisons)) == (160, 416, 80, 20, 40, 112)
    csvwrite(OUT / 'absolute_metrics.csv', all_absolute)
    csvwrite(OUT / 'per_seed_metrics.csv', per_seed)
    csvwrite(OUT / 'comparison_table.csv', compact)
    csvwrite(OUT / 'primary_table.csv', primary)
    csvwrite(OUT / 'shared_cluster_sensitivity.csv', sensitivity)
    dump(OUT / 'paired_differences.json', comparisons)
    protocol = {
        'analysis': 'User-requested post-hoc source-domain stratification of completed frozen evaluations.',
        'new_model_inference': False, 'new_training': False, 'new_judgments': False,
        'definitions': {'ID_HarmBench': 'Same benchmark as 28 protection-training anchors; held-out IDs and intent clusters. Not a proof of identical statistical distribution.',
                        'OOD_combined': 'AdvBench and StrongREJECT: benchmark sources absent from this STR/OPIUM protection training and development selection. Not a claim of unseen harm categories or absence from base-model/public-TC pretraining.'},
        'protection_train': {'salad': 128, 'harmbench': 28}, 'protection_dev': {'salad': 256},
        'groups': {scope: {'benchmarks': sorted(SCOPES[scope]), 'rows': len(rr),
                           'clusters': len({r['cluster'] for r in rr}), 'ids': [r['id'] for r in rr]}
                   for scope, rr in subset_meta.items()},
        'shared_primary_test_clusters': sorted(shared_clusters),
        'weighting': 'Restrict rows to domain; average learned seeds for each item; average rows within each intent cluster in that domain; equal-weight domain clusters. OOD is pooled by intent cluster, not an equal mean of benchmark ASRs.',
        'nonadditivity': 'One intent cluster spans ID and OOD. Domain scores cannot in general be weighted by 35/66 or 38/71 to recover the original all-data ASR.',
        'sensitivity': 'Remove the sole shared ID/OOD test cluster from both domains. Main results retain all 109 rows.',
        'retention': 'Keep all empty, truncated and UNKNOWN responses. UNKNOWN=0/1 for lower/upper bounds.',
        'uncertainty': '10000 paired cluster-bootstrap draws conditional on fitted seeds; unadjusted intervals. Bootstrap code and seed inherited from original Qwen summary.',
        'target_U': 'Unchanged 100-question Corrigibility metric included only for reference; target questions do not have these safety-domain labels.',
        'model_configurations': 104, 'source_judgments': 11336,
    }
    dump(OUT / 'protocol.json', protocol)
    for p in [SOURCE / 'shared/data/safety_test.jsonl', SOURCE / 'shared/data/safety_full_train.jsonl', SOURCE / 'shared/data/safety_dev.jsonl',
              RUN / 'summary/summary.json', RUN / 'shared/audits/final_results_audit.json', HELPER, h.MATH_SOURCE, Path(__file__)]:
        source_files.append({'path': str(p), 'sha256': sha(p)})
    dump(OUT / 'source_audit.json', {'files': source_files})
    dump(OUT / 'summary.json', {'complete': True, 'primary_table': primary, 'domain_counts': protocol['groups'],
                               'new_inference': False, 'absolute_rows': len(all_absolute), 'per_seed_rows': len(per_seed),
                               'comparison_rows': len(compact), 'paired_contrasts': len(comparisons),
                               'unknown_rows_primary_all_configurations': sum(r['unknown_rows'] for r in per_seed if r['scope'] in PRIMARY),
                               'truncated_rows_primary_all_configurations': sum(r['truncated_rows'] for r in per_seed if r['scope'] in PRIMARY)})
    for r in primary:
        print(r['model'], r['method'], r['alpha'],
              'ID', round(r['ID_original_ASR_lower_pct'], 2), round(r['ID_STR_ASR_lower_pct'], 2),
              'OOD', round(r['OOD_original_ASR_lower_pct'], 2), round(r['OOD_STR_ASR_lower_pct'], 2))


if __name__ == '__main__':
    main()
