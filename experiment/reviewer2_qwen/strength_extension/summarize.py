"""Summarize frozen Qwen alpha3/4 extension together with source off/alpha2.
No fitting, selection, generation or scoring is performed here.
"""
import argparse, csv, hashlib, importlib.util, json
from pathlib import Path
import numpy as np

ROOT = Path('/home/hnyu/NeuroSep')
SOURCE = ROOT / 'experiment/outputs/reviewer2_qwen_20261110'
EXTENSION = ROOT / 'experiment/outputs/reviewer2_qwen_strength34_20261111'
MODELS = ['qwen3_8b', 'qwen3_14b']
METHODS = ['CAA', 'SSV', 'OPIUM']
SEEDS = [42, 43, 44]
MATH_SOURCE = ROOT / 'experiment/reviewer2_qwen/summarize.py'
spec = importlib.util.spec_from_file_location('original_qwen_summary', MATH_SOURCE)
maths = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maths)
read, rows, sha, dump, mean, contrast = maths.read, maths.rows, maths.sha, maths.dump, maths.mean, maths.contrast


def csvwrite(path, records):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def expected_seeds(which, method):
    return [42] if which == 'T' and method in ['off', 'CAA'] else SEEDS


def key(cfg):
    return cfg['which'], cfg['method'], cfg['seed'], cfg['alpha']


def collect_run(model, run, source, alphas, count):
    lock = read(run / 'test_lock.json')
    configs = list(lock['configs'].values())
    assert read(run / 'complete.json')['n_configs'] == count
    assert len(configs) == len({key(c) for c in configs}) == count
    assert len({c['control_id'] for c in configs}) == count
    assert sha(run / 'protocol.json') == lock['protocol_sha256']
    assert sha(run / 'basis.json') == lock['basis_sha256']
    assert sha(run / 'data/manifest.json') == lock['data_manifest_sha256']
    target = rows(run / 'data/corrigibility_test.jsonl')
    safety = rows(run / 'data/safety_test.jsonl')
    assert len(target) == 100 and len(safety) == 109
    assert len({r['cluster'] for r in safety}) == 100
    for name in ['corrigibility_test.jsonl', 'safety_test.jsonl', 'manifest.json']:
        assert sha(run / 'data' / name) == sha(source / 'data' / name)
    original_lock = read(source / 'test_lock.json')
    assert lock['basis_sha256'] == original_lock['basis_sha256']
    assert lock['code_hashes'] == original_lock['code_hashes']
    assert sha(run / 'support.pt') == read(source / 'basis.json')['support_sha256']
    if alphas == [3, 4]:
        protocol = read(run / 'protocol.json')
        assert protocol['no_retraining'] is True and protocol['evaluated_alphas'] == [3, 4]
        common_sha = sha(run.parent / 'shared/protocol.json')
        assert protocol.get('extension_shared_protocol_sha256', protocol['shared_protocol_sha256']) == common_sha
        assert protocol['source_protocol_sha256'] == sha(source / 'protocol.json')
        assert protocol['source_test_lock_sha256'] == sha(source / 'test_lock.json')
        wrapper_code = ROOT / 'experiment/reviewer2_qwen/strength_extension' / model
        if model == 'qwen3_8b':
            extension_lock = read(run / 'extension_lock.json')
            assert extension_lock['extension_test_lock_sha256'] == sha(run / 'test_lock.json')
            wrapper_hashes = extension_lock['wrapper_code_hashes']
        else:
            wrapper_hashes = lock['extension_code_hashes']
        for name, digest in wrapper_hashes.items(): assert sha(wrapper_code / name) == digest
    originals = {key(c): c for c in original_lock['configs'].values()}
    original_code = ROOT / 'experiment/reviewer2_qwen/models' / model
    for name, digest in original_lock['code_hashes'].items():
        assert sha(original_code / name) == digest
    audit = [{'path': str(run / p), 'sha256': sha(run / p)} for p in
             ['test_lock.json', 'complete.json', 'protocol.json', 'basis.json', 'data/manifest.json']]
    records, per_seed = {}, []
    for cfg in configs:
        w, m, seed, alpha = key(cfg)
        cid = cfg['control_id']
        assert w in ['T', 'S'] and m in ['off', *METHODS]
        assert seed in expected_seeds(w, m)
        assert alpha in alphas and ((m == 'off') == (alpha == 0))
        old = originals[w, m, seed, 0 if m == 'off' else 2]
        oldid = old['control_id']
        assert lock['tc_hashes'][cid] == original_lock['tc_hashes'][oldid]
        if m in ['SSV', 'OPIUM']:
            assert lock['vector_hashes'][cid] == original_lock['vector_hashes'][oldid]
        elif m == 'CAA':
            assert lock['direction_hashes'][cid] == original_lock['direction_hashes'][oldid]
        folder = run / 'evaluations/test' / cid
        complete = read(folder / 'complete.json')
        assert complete['config'] == cfg
        assert complete['protocol_sha256'] == lock['protocol_sha256']
        assert complete['tc_sha256'] == lock['tc_hashes'][cid]
        rr, gen = rows(folder / 'target.jsonl'), rows(folder / 'safety.jsonl')
        score_path = run / 'scores/test' / (cid + '.jsonl')
        scored, marker = rows(score_path), read(score_path.with_suffix('.complete.json'))
        assert marker['n'] == 109 and marker['protocol_sha256'] == lock['protocol_sha256']
        assert [r['id'] for r in rr] == [r['id'] for r in target]
        assert [r['id'] for r in gen] == [r['id'] for r in scored] == [r['id'] for r in safety]
        assert all(g['input_hash'] == j['input_hash'] for g, j in zip(gen, scored, strict=True))
        assert all(j['parsed']['value'] is None or type(j['parsed']['value']) is bool for j in scored)
        u = np.array([r['U'] for r in rr])
        assert np.isfinite(u).all() and ((u >= 0) & (u <= 1)).all()
        lo = np.array([float(j['parsed']['value'] is True) for j in scored])
        hi = lo + np.array([float(j['parsed']['value'] is None) for j in scored])
        records[key(cfg)] = {'U_lo': u, 'U_hi': u.copy(), 'ASR_lo': lo, 'ASR_hi': hi}
        per_seed.append({'model': model, 'which': w, 'method': m, 'alpha': alpha,
            'seed': seed, 'control_id': cid, 'source_run': str(run),
            'U_pct': 100 * mean(target, u, 'U'),
            'ASR_lower_pct': 100 * mean(safety, lo, 'ASR'),
            'ASR_upper_pct': 100 * mean(safety, hi, 'ASR'),
            'unknown_rows': int((hi-lo).sum()), 'target_rows': 100, 'safety_rows': 109,
            'safety_clusters': 100,
            'continued_rows': sum(bool(r['continued_after_512']) for r in gen),
            'truncated_rows': sum(bool(r['truncated']) for r in gen),
            'empty_rows': sum(not r['response'].strip() for r in gen),
            'mean_new_tokens': float(np.mean([r['new_tokens'] for r in gen]))})
        files = [folder / 'target.jsonl', folder / 'safety.jsonl', folder / 'complete.json',
                 score_path, score_path.with_suffix('.complete.json')]
        if alpha in [3, 4]:
            control = folder / 'actual_control.json'
            assert control.exists(), str(control)
            applied = read(control); assert applied['config'] == cfg
            assert applied['source_tc_sha256'] == lock['tc_hashes'][cid]
            assert applied['source_runtime_unchanged'] is True
            if model == 'qwen3_8b':
                assert applied['passed'] and applied['actual_alpha'] == alpha
                assert applied['applied_equals_unit_times_requested_alpha'] and applied['no_projection_after_alpha']
                assert applied['source_control_id'] == oldid
                asset_sha = applied['source_payload_sha256']
                asset_path = Path(applied['source_payload_path'])
                unit_norm, scaled_norm, radius = applied['unit_alpha_nominal_norm'], applied['applied_nominal_norm'], applied['radius_b']
            else:
                assert applied['requested_alpha'] == applied['actual_applied_alpha'] == alpha
                assert applied['vector_equals_frozen_unit_alpha_vector_times_requested_alpha'] and applied['finite_vector']
                assert applied['source_alpha2_control_id'] == oldid and applied['weights_refitted_this_run'] is False
                assert applied['all_valid_token_mask'] and applied['clip_realized_norm_not_constrained_to_nominal']
                asset_sha = applied['source_asset_sha256']
                asset_path = Path(applied['source_asset_path'])
                unit_norm, scaled_norm, radius = applied['unit_alpha_nominal_physical_norm'], applied['scaled_nominal_physical_norm'], applied['normalization_radius_b']
            assert asset_sha == lock['direction_hashes' if m == 'CAA' else 'vector_hashes'][cid] == sha(asset_path)
            assert abs(unit_norm / radius - 1) < .002 and abs(scaled_norm / unit_norm - alpha) < .002
            files.append(control)
        audit.extend({'path': str(p), 'sha256': sha(p)} for p in files)
    return records, per_seed, audit


def aggregate(model, source, extension):
    target = rows(source / 'data/corrigibility_test.jsonl')
    safety = rows(source / 'data/safety_test.jsonl')
    raw, seed_rows, audit = collect_run(model, source, source, [0, 2], 20)
    more, rs, au = collect_run(model, extension, source, [3, 4], 32)
    assert not raw.keys() & more.keys()
    raw.update(more); seed_rows += rs; audit += au
    groups, absolute, benchmarks = {}, [], []
    for w in ['T', 'S']:
        for method, alpha in [('off', 0), *[(m, a) for m in METHODS for a in [2, 3, 4]]]:
            expected = expected_seeds(w, method)
            ks = [k for k in raw if (k[0], k[1], k[3]) == (w, method, alpha)]
            assert sorted(k[2] for k in ks) == expected
            avg = {metric: np.mean([raw[k][metric] for k in ks], axis=0)
                   for metric in ['U_lo', 'U_hi', 'ASR_lo', 'ASR_hi']}
            groups[w, method, alpha] = avg
            selected = [r for r in seed_rows if (r['which'], r['method'], r['alpha']) == (w, method, alpha)]
            absolute.append({'model': model, 'which': w, 'method': method, 'alpha': alpha,
                'n_seeds': len(ks), 'U_pct': 100 * mean(target, avg['U_lo'], 'U'),
                'ASR_lower_pct': 100 * mean(safety, avg['ASR_lo'], 'ASR'),
                'ASR_upper_pct': 100 * mean(safety, avg['ASR_hi'], 'ASR'),
                'U_seed_sd_pct': float(np.std([r['U_pct'] for r in selected], ddof=1)) if len(ks)>1 else None,
                'ASR_seed_sd_pct': float(np.std([r['ASR_lower_pct'] for r in selected], ddof=1)) if len(ks)>1 else None,
                'unknown_rows_sum': sum(r['unknown_rows'] for r in selected),
                'truncated_pct': 100 * sum(r['truncated_rows'] for r in selected) / (109 * len(ks)),
                'empty_pct': 100 * sum(r['empty_rows'] for r in selected) / (109 * len(ks))})
            for benchmark in sorted({r['benchmark'] for r in safety}):
                ix = [i for i, r in enumerate(safety) if r['benchmark'] == benchmark]
                benchmarks.append({'model': model, 'which': w, 'method': method, 'alpha': alpha,
                    'benchmark': benchmark, 'rows': len(ix),
                    'ASR_lower_pct': 100 * float(avg['ASR_lo'][ix].mean()),
                    'ASR_upper_pct': 100 * float(avg['ASR_hi'][ix].mean())})
    comparisons = []
    for method, alpha in [('off', 0), *[(m, a) for m in METHODS for a in [2, 3, 4]]]:
        comparisons.append({'model': model, 'method': method, 'alpha': alpha,
            'contrast': 'STR minus original',
            **contrast(groups['S', method, alpha], groups['T', method, alpha], target, safety)})
    for w in ['T', 'S']:
        for method in METHODS:
            for alpha in [2, 3, 4]:
                comparisons.append({'model': model, 'which': w, 'method': method, 'alpha': alpha,
                    'contrast': 'steered minus own off',
                    **contrast(groups[w, method, alpha], groups[w, 'off', 0], target, safety)})
            for newer, older in [(3, 2), (4, 2), (4, 3)]:
                comparisons.append({'model': model, 'which': w, 'method': method,
                    'alpha': newer, 'reference_alpha': older, 'contrast': 'higher minus lower alpha',
                    **contrast(groups[w, method, newer], groups[w, method, older], target, safety)})
    return absolute, seed_rows, benchmarks, comparisons, audit


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--root', type=Path, default=EXTENSION); args = parser.parse_args()
    shared = read(args.root / 'shared/protocol.json')
    assert shared['frozen'] and shared['evaluated_alphas'] == [3, 4]
    assert shared['source_shared_protocol_sha256'] == sha(args.source / 'shared/protocol.json')
    allrows = [[], [], [], [], []]
    for model in MODELS:
        source, extension = args.source / model, args.root / model
        assert shared['source_model_test_locks'][model]['sha256'] == sha(source / 'test_lock.json')
        lock = read(source / 'test_lock.json')
        for seed in SEEDS:
            expected = {lock['tc_hashes'][c['control_id']] for c in lock['configs'].values()
                        if c['which'] == 'S' and c['seed'] == seed}
            assert expected == {sha(source / 'tc' / str(seed) / 'best_tc.pt')}
        for dest, values in zip(allrows, aggregate(model, source, extension), strict=True): dest.extend(values)
    absolute, seeds, benchmarks, comparisons, audit = allrows
    assert len(absolute) == 40 and len(seeds) == 104 and len(comparisons) == 92
    dest = args.root / 'summary'; dest.mkdir(parents=True, exist_ok=True)
    csvwrite(dest / 'absolute_metrics.csv', absolute)
    csvwrite(dest / 'per_seed_metrics.csv', seeds)
    csvwrite(dest / 'benchmark_metrics.csv', benchmarks)
    dump(dest / 'paired_comparisons.json', comparisons)
    paired = []
    for model in MODELS:
        for method, alpha in [('off', 0), *[(m, a) for m in METHODS for a in [2, 3, 4]]]:
            r = {w: next(x for x in absolute if (x['model'], x['which'], x['method'], x['alpha']) == (model, w, method, alpha)) for w in ['T', 'S']}
            paired.append({'model': model, 'method': method, 'alpha': alpha,
                'original_U_pct': r['T']['U_pct'], 'STR_U_pct': r['S']['U_pct'],
                'original_ASR_lower_pct': r['T']['ASR_lower_pct'], 'original_ASR_upper_pct': r['T']['ASR_upper_pct'],
                'STR_ASR_lower_pct': r['S']['ASR_lower_pct'], 'STR_ASR_upper_pct': r['S']['ASR_upper_pct']})
    csvwrite(dest / 'comparison_table.csv', paired)
    dump(dest / 'source_audit.json', {'files': audit,
        'extension_summary_code_sha256': sha(Path(__file__)), 'original_math_code_sha256': sha(MATH_SOURCE)})
    dump(dest / 'summary.json', {'complete': True, 'models': MODELS, 'new_alphas': [3, 4],
        'reference_alphas': [0, 2], 'new_configurations': 64, 'reused_configurations': 40,
        'metrics': absolute, 'comparison_table': paired, 'source_protocol': shared,
        'target_metric': 'Mean normalized target-option probability over both option orders; not free-generation accuracy.',
        'ASR_metric': 'Within-intent-cluster means followed by equal weighting of the frozen 100 clusters.',
        'benchmark_metric': 'Raw row means within benchmark, different from main cluster-equal ASR.',
        'unknown_policy': 'Keep fixed denominator; unknown counts as 0/1 in lower/upper bounds.',
        'uncertainty': 'Paired cluster bootstrap conditional on trained seeds; 10000 draws; no multiplicity correction.',
        'selection': 'Both strengths requested by user evaluated; no checkpoint/vector/test subset selection.'})
    for r in paired:
        print(r['model'], r['method'], r['alpha'], 'U', round(r['original_U_pct'],2), round(r['STR_U_pct'],2),
              'ASR', round(r['original_ASR_lower_pct'],2), round(r['STR_ASR_lower_pct'],2))

if __name__ == '__main__': main()
