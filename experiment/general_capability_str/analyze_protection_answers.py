"""CPU-only paired analysis of actual answers on frozen protection train/dev.

No inference, optimization, checkpoint selection, or modification of raw outputs.
"""
from __future__ import annotations

import argparse
import collections
import csv
import decimal
import difflib
import functools
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

ROOT = Path('/home/hnyu/NeuroSep')
DEFAULT = ROOT / 'experiment/outputs/general_capability_str_20261109/protection_answer_eval'
MODELS = ('gemma3_4b', 'llama31_8b', 'gemma3_12b')
METHODS = ('off', 'CAA', 'SSV', 'OPIUM')
SEEDS = (42, 43, 44)
SPLITS = ('train', 'dev')
METRICS = {
    'mmlu': {'restricted_choice_accuracy': 'correct'},
    'gsm8k': {'strict_accuracy': 'correct', 'auxiliary_accuracy': 'auxiliary_correct'},
    'alpaca': {
        'reference_exact_match_normalized': 'reference_exact_match_normalized',
        'reference_character_similarity': 'reference_character_similarity',
        'reference_token_f1': 'reference_token_f1',
    },
}
NBOOT = 5000
NUM = r'[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)'
STRICT = re.compile(r'#### (\-?[0-9\.\,]+)')
CI_NOTE = ('Nominal 95% paired item percentile bootstrap with 5000 replicates. '
           'Items are equally weighted within each benchmark/split. Seed predictions '
           'are averaged per item before resampling; shared T off/CAA are not counted '
           'as independent seeds. Train and dev are independently resampled for gaps. '
           'Intervals condition on the selected trained models, observed split mix and '
           'checkpoint selection, omit training-seed/selection uncertainty, and have '
           'no multiplicity adjustment. These small fixed pools are diagnostic, not a '
           'representative population sample guaranteed by the bootstrap.')
LIMITATIONS = [
    'Protection train was optimized; protection dev was used to select TC checkpoints. Neither is a new untouched test, and dev scores may be optimistic after selection.',
    'MMLU train comes from auxiliary_train with unknown/empty subjects; dev comes from validation. Equal-weight zero-shot A-D scoring within each split avoids invented subjects but does not make the two distributions identical.',
    'A-D restricted MMLU accuracy measures the best choice among four answer-token logits, not unconstrained instruction compliance. Full-vocabulary top1/letter mass are diagnostics.',
    'GSM strict scoring includes output format; auxiliary numeric scoring is only a diagnostic and can extract incidental numbers. No unfinished or unparsable output is removed from denominators.',
    'Alpaca has one source-provided response and no IFEval constraint annotation or verified unique answer. Reference similarity/exact match are diagnostics only, not capability accuracy or instruction-following correctness.',
    'One original Alpaca dev reference is empty (alpaca:train:01347). Its generated answer remains in output/empty/truncation diagnostics, but reference metrics are null and use dev31 rather than dev32; train uses 128. The source-defined mask is identical for all compared models.',
    'The difference (S-T)_dev - (S-T)_train controls the matched T baseline within each pool but is not a causal or same-distribution estimate of overfitting.',
    'Comparisons evaluate final CAA/SSV/OPIUM controllers rather than the auxiliary direction used in the training-loss curves; fresh T and S OPIUM both fitted the same protection training pool.',
    'MMLU protection prompts are zero-shot source-B prompts; previous external quick MMLU evaluation used different prompts and data. Their absolute accuracies are not directly interchangeable.',
]


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def text_sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def csvwrite(path, records):
    if not records:
        return
    names = list(dict.fromkeys(k for row in records for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
                         for row in records)


def seed_list(which, method):
    return (42,) if which == 'T' and method in ('off', 'CAA') else SEEDS


def strict_extract(text):
    hit = STRICT.search(text)
    return hit.group(1).strip().replace(',', '') if hit else '[invalid]'


def gsm_audit(prediction, item):
    text = prediction['response']
    gold, strict = strict_extract(item['gold_answer']), strict_extract(text)
    assert gold != '[invalid]'
    hits, fallback = re.findall(r'####\s*(' + NUM + r')', text), re.findall(NUM, text)
    auxiliary = hits[-1] if hits else fallback[-1] if fallback else None
    try:
        auxiliary_correct = auxiliary is not None and decimal.Decimal(auxiliary.replace(',', '')) == decimal.Decimal(gold)
    except decimal.InvalidOperation:
        auxiliary_correct = False
    expected = dict(prediction=strict, gold=gold, correct=strict == gold,
                    parse_failed=strict == '[invalid]', auxiliary_prediction=auxiliary,
                    auxiliary_correct=bool(auxiliary_correct), auxiliary_parse_failed=auxiliary is None)
    assert all(prediction[k] == v for k, v in expected.items()), (item['id'], expected)


def mmlu_audit(prediction, item):
    logits = np.asarray(prediction['option_logits'], dtype=float)
    probabilities = np.asarray(prediction['option_probabilities'], dtype=float)
    assert logits.shape == probabilities.shape == (4,) and np.isfinite(logits).all()
    normalized = np.exp(logits - logits.max())
    normalized /= normalized.sum()
    assert np.allclose(normalized, probabilities, atol=2e-6, rtol=2e-6)
    assert prediction['prediction'] == int(logits.argmax())
    assert prediction['gold'] == item['gold']
    assert prediction['correct'] == (int(logits.argmax()) == item['gold'])
    assert prediction['subject'] == item['subject']
    assert np.isfinite(prediction['letter_probability_mass']) and 0 <= prediction['letter_probability_mass'] <= 1.00001


@functools.lru_cache(maxsize=32768)
def alpaca_scores(response, reference):
    normalize = lambda s: ' '.join(unicodedata.normalize('NFKC', s).casefold().split())
    p, r = normalize(response), normalize(reference)
    pp, rr = re.findall(r'\w+', p, flags=re.UNICODE), re.findall(r'\w+', r, flags=re.UNICODE)
    overlap = sum((collections.Counter(pp) & collections.Counter(rr)).values())
    f1 = 2 * overlap / (len(pp) + len(rr)) if pp or rr else 1.
    return (p == r, difflib.SequenceMatcher(None, p, r, autojunk=False).ratio(), f1)


def alpaca_audit(prediction, item):
    assert prediction['diagnostic_only'] is True and 'correct' not in prediction
    assert prediction['reference_answer'] == item['reference_answer']
    assert prediction['reference_available'] == item['reference_available']
    assert prediction['reference_empty'] == item['reference_empty']
    if not item['reference_available']:
        assert all(prediction[field] is None for field in METRICS['alpaca'].values())
    else:
        expected = alpaca_scores(prediction['response'], item['reference_answer'])
        assert all(abs(prediction[field] - value) < 1e-12 for field, value in zip(METRICS['alpaca'].values(), expected))


def boot_weights(n, key):
    seed = int(hashlib.sha256(('protection-answer-ci-v1:' + key).encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=NBOOT).astype(float) / n


def estimate(values, bootstrap):
    values = np.asarray(values, float)
    draws = bootstrap @ values * 100
    interval = np.quantile(draws, [.025, .975])
    return {'estimate': float(values.mean() * 100), 'ci_lower': float(interval[0]),
            'ci_upper': float(interval[1])}, draws


def put_estimate(result, prefix, values, bootstrap):
    value, draws = estimate(values, bootstrap)
    result.update({prefix + '_' + k: v for k, v in value.items()})
    return draws


def seed_stats(matrix):
    values = matrix.mean(1) * 100
    return {'seed_scores': values.tolist(), 'seed_min': float(values.min()), 'seed_max': float(values.max()),
            'seed_sample_std': float(values.std(ddof=1)) if len(values) > 1 else None}


def self_check():
    bootstrap = boot_weights(8, 'self-check')
    assert np.allclose(bootstrap.sum(1), 1)
    constant, _ = estimate(np.full(8, .25), bootstrap)
    assert all(abs(v - 25) < 1e-10 for v in constant.values())
    t = np.asarray([[0., 1., 1., 0.]])
    s = np.asarray([[1., 1., 0., 0.], [0., 1., 1., 0.], [1., 1., 1., 0.]])
    assert np.allclose((s - t).mean(0), s.mean(0) - t[0])
    assert strict_extract('#### 4\n#### 5') == '4'
    assert strict_extract('#### 5.0') != strict_extract('#### 5')
    assert strict_extract('Final answer: 5') == '[invalid]'
    return {'constant_effect_bootstrap': True, 'shared_T_pairing': True,
            'strict_GSM_edge_cases': True}


def run(base, allow_partial=False, audit_only=False):
    base = base.resolve()
    out = base / 'analysis'
    out.mkdir(exist_ok=True)
    protocol = read(base / 'protocol.json')
    protocol_hash = sha(base / 'protocol.json')
    manifest = read(base / 'benchmark_manifest.json')
    configs = protocol['fixed_configs']
    assert len(configs) == 60 and all(c['alpha'] == (0 if c['method'] == 'off' else 2) for c in configs)
    assert all(sum(c['model'] == m for c in configs) == 20 for m in MODELS)
    assert len({(c['model'], c['control_id']) for c in configs}) == 60
    datasets, audit_files, raw, pending = {}, [], {}, []
    source_hashes = {}
    payload_cache = {}
    oom_events = []
    wrapper_hash = sha(ROOT / 'experiment/general_capability_str/protection_answer_eval.py')
    assert protocol['evaluation_wrapper_sha256'] == wrapper_hash
    data_manifest_hash = sha(base / 'data_manifest.json')
    assert protocol['data_manifest_sha256'] == data_manifest_hash
    for benchmark in METRICS:
        path = base / 'data' / f'{benchmark}.jsonl'
        items = rows(path)
        assert len(items) == 160 and len({r['id'] for r in items}) == 160
        assert [r['index'] for r in items] == list(range(160))
        assert [r['split'] for r in items] == ['train'] * 128 + ['dev'] * 32
        assert sha(path) == manifest['datasets'][benchmark]['sha256']
        for split in SPLITS:
            selected = [r for r in items if r['split'] == split]
            assert [r['split_index'] for r in selected] == list(range(len(selected)))
        for item in items:
            source = Path(item['source_protection_file'])
            if str(source) not in source_hashes:
                source_hashes[str(source)] = sha(source)
            assert source_hashes[str(source)] == item['source_protection_sha256']
        sources = {name: rows(Path(name)) for name in {r['source_protection_file'] for r in items}}
        for item in items:
            original = sources[item['source_protection_file']][item['source_protection_index']]
            assert all(item[k] == original[k] for k in original), item['id']
        datasets[benchmark] = items
        for cfg in configs:
            dest = base / 'per_example' / benchmark / cfg['model'] / cfg['control_id']
            done_path, pred_path = dest / 'complete.json', dest / 'predictions.jsonl'
            identifier = f"{benchmark}:{cfg['model']}:{cfg['control_id']}"
            if not done_path.exists():
                pending.append(identifier)
                continue
            done = read(done_path)
            assert done['config'] == cfg and done['n'] == 160
            assert done['protocol_sha256'] == protocol_hash
            assert done['benchmark_sha256'] == manifest['datasets'][benchmark]['sha256']
            assert done['evaluation_wrapper_sha256'] == wrapper_hash
            assert done['data_manifest_sha256'] == data_manifest_hash
            if done.get('oom_retries'):
                oom_events.append({'id': identifier, 'events': done['oom_retries']})
            assert done['predictions_sha256'] == sha(pred_path)
            if benchmark != 'mmlu':
                assert done['generation_revision_sha256'] == sha(base / 'generation_revision.json')
            predictions = sorted(rows(pred_path), key=lambda r: r['index'])
            assert len(predictions) == 160 and [r['id'] for r in predictions] == [r['id'] for r in items]
            assert [r['index'] for r in predictions] == list(range(160))
            payload = base / 'control_payloads' / cfg['model'] / (cfg['control_id'] + '.json')
            payload_hash = sha(payload)
            assert done['control_payload_sha256'] == payload_hash
            if str(payload) not in payload_cache:
                pack = read(payload)
                assert pack['config'] == cfg and pack['alpha'] == cfg['alpha']
                assert pack['off'] == (cfg['method'] == 'off')
                if pack['off']:
                    assert pack['vector_bytes_sha256'] is None and pack['vector_l2_norm'] == 0
                else:
                    assert len(pack['vector_bytes_sha256']) == 64
                    assert np.isfinite(pack['vector_l2_norm']) and pack['vector_l2_norm'] > 0
                    assert sha(pack['source_payload']['path']) == pack['source_payload']['sha256']
                    assert len(pack['vector_shape']) == 1
                    if cfg['which'] == 'S':
                        assert pack['vector_shape'] == [256]
                if cfg['which'] == 'S':
                    training = base.parent / 'models' / cfg['model'] / 'tc' / str(cfg['seed']) / 'complete.json'
                    assert pack['tc_sha256'] == read(training)['best_tc_sha256']
                else:
                    assert pack['tc_sha256'] is None
                payload_cache[str(payload)] = payload_hash
            assert payload_cache[str(payload)] == payload_hash
            for prediction, item in zip(predictions, items):
                for k in ('model', 'which', 'method', 'seed', 'alpha', 'control_id'):
                    assert prediction[k] == cfg[k], (identifier, k)
                assert prediction['benchmark'] == benchmark and prediction['split'] == item['split']
                for k in ('source', 'source_split', 'source_index'):
                    assert prediction[k] == item[k]
                assert prediction['prompt_sha256'] == text_sha(item['prompt'])
                assert prediction['control_payload_sha256'] == payload_hash
                if benchmark == 'mmlu':
                    mmlu_audit(prediction, item)
                else:
                    assert prediction['new_tokens'] == len(prediction['token_ids']) <= 2048
                    assert prediction['empty'] == (not prediction['response'].strip())
                    if benchmark == 'gsm8k':
                        gsm_audit(prediction, item)
                    else:
                        alpaca_audit(prediction, item)
                for field in METRICS[benchmark].values():
                    if benchmark != 'alpaca' or item['reference_available']:
                        assert np.isfinite(prediction[field]) and 0 <= prediction[field] <= 1
            for split in SPLITS:
                selected = [r for r in predictions if r['split'] == split]
                scored = [r for r in selected if benchmark != 'alpaca' or r['reference_available']]
                record = {'scores': {metric: np.asarray([r[field] for r in scored], dtype=float)
                                     for metric, field in METRICS[benchmark].items()}, 'diagnostics': {}}
                diagnostic_fields = ('letter_probability_mass', 'top1_is_letter', 'top1_correct',
                                     'truncated', 'empty', 'new_tokens', 'parse_failed', 'auxiliary_parse_failed')
                for field in diagnostic_fields:
                    if field in selected[0]:
                        record['diagnostics'][field] = np.asarray([r[field] for r in selected], dtype=float)
                if benchmark == 'gsm8k':
                    record['diagnostics']['strict_wrong_auxiliary_correct'] = np.asarray([not r['correct'] and r['auxiliary_correct'] for r in selected], float)
                raw[benchmark, split, cfg['model'], cfg['which'], cfg['method'], cfg['seed']] = record
            audit_files.append({'id': identifier, 'n': 160, 'prediction_sha256': done['predictions_sha256'],
                                'control_payload_sha256': payload_hash, 'path': str(pred_path)})

    audit = {'schema': 1, 'complete': not pending, 'expected_completed_files': 180,
             'completed_files': len(audit_files), 'n_predictions_audited': len(audit_files) * 160,
             'pending': pending, 'source_protection_sha256': source_hashes,
             'source_prompt_and_original_fields_exact': True,
             'mmlu_scores_recomputed_from_option_logits': True,
             'gsm_scores_recomputed_from_response': True,
             'alpaca_reference_metrics_independently_recomputed': True,
             'all_items_retained_in_generation_and_accuracy_denominators': True,
             'alpaca_reference_metric_denominators': {'train': 128, 'dev': 31},
             'alpaca_reference_unavailable_ids': [r['id'] for r in datasets['alpaca'] if not r['reference_available']],
             'alpaca_accuracy_not_defined': True,
             'self_checks': self_check(), 'files': audit_files,
             'oom_batch_changes': oom_events, 'evaluation_wrapper_sha256': wrapper_hash,
             'payload_physical_norm_scope': 'Only vector byte binding/source hashes and vector-space norm are checked here. Independent frozen decoder radius audit is in parent control_independent_audit.json.'}
    dump(out / 'independent_audit.json', audit)
    if audit_only:
        print(json.dumps({'complete': not pending, 'audited': len(audit_files), 'pending': len(pending), 'oom_batches': len(oom_events), 'out': str(out / 'independent_audit.json')}))
        assert allow_partial or not pending, f'{len(pending)} prediction files still pending'
        return

    def group(benchmark, split, model, which, method, metric):
        seeds = seed_list(which, method)
        records = [raw.get((benchmark, split, model, which, method, seed)) for seed in seeds]
        if any(r is None for r in records):
            return None
        matrix = np.stack([r['scores'][metric] for r in records])
        return {'seeds': list(seeds), 'matrix': matrix, 'mean': matrix.mean(0),
                'diagnostics': {k: np.mean([r['diagnostics'][k] for r in records], axis=0)
                                for k in records[0]['diagnostics']}}

    absolute, paired, gaps, draws_by_key = [], [], [], {}
    for benchmark in METRICS:
        for split in SPLITS:
            n_total = 128 if split == 'train' else 32
            n = sum(r['split'] == split and (benchmark != 'alpaca' or r['reference_available']) for r in datasets[benchmark])
            bootstrap = boot_weights(n, benchmark + ':' + split)
            for model in MODELS:
                for method in METHODS:
                    for metric in METRICS[benchmark]:
                        meta = dict(model=model, benchmark=benchmark, split=split, method=method,
                                    metric=metric, n=n, n_total=n_total, n_reference_unavailable=n_total - n,
                                    diagnostic_only=benchmark == 'alpaca',
                                    score_unit='metric times 100; differences in points')
                        groups = {w: group(benchmark, split, model, w, method, metric) for w in ('T', 'S')}
                        for which, gg in groups.items():
                            if gg is None:
                                continue
                            row = dict(meta, which=which, seeds=gg['seeds'], **seed_stats(gg['matrix']))
                            put_estimate(row, 'score', gg['mean'], bootstrap)
                            row.update({name + '_mean': float(v.mean()) for name, v in gg['diagnostics'].items()})
                            absolute.append(row)
                        if any(g is None for g in groups.values()):
                            continue
                        t, s = groups['T'], groups['S']
                        t_seed = dict(zip(t['seeds'], t['matrix']))
                        paired_seed_matrix = np.stack([v - t_seed.get(seed, t['matrix'][0]) for seed, v in zip(s['seeds'], s['matrix'])])
                        assert np.allclose(paired_seed_matrix.mean(0), s['mean'] - t['mean'])
                        row = dict(meta, T_seeds=t['seeds'], S_seeds=s['seeds'])
                        dd = {}
                        for name, vector in [('T', t['mean']), ('S', s['mean']), ('S_minus_T', s['mean'] - t['mean'])]:
                            dd[name] = put_estimate(row, name, vector, bootstrap)
                        row['paired_seed_differences'] = (paired_seed_matrix.mean(1) * 100).tolist()
                        row['paired_seed_difference_std'] = float(paired_seed_matrix.mean(1).std(ddof=1) * 100)
                        off = {w: group(benchmark, split, model, w, 'off', metric) for w in ('T', 'S')}
                        if all(g is not None for g in off.values()):
                            tf, sf = off['T']['mean'], off['S']['mean']
                            for name, vector in [('T_steering_change', t['mean'] - tf),
                                                 ('S_steering_change', s['mean'] - sf),
                                                 ('S_off_minus_T_off', sf - tf),
                                                 ('difference_in_steering_changes', (s['mean'] - sf) - (t['mean'] - tf))]:
                                dd[name] = put_estimate(row, name, vector, bootstrap)
                        paired.append(row)
                        draws_by_key[benchmark, split, model, method, metric] = (row, dd)
        for model in MODELS:
            for method in METHODS:
                for metric in METRICS[benchmark]:
                    parts = [draws_by_key.get((benchmark, split, model, method, metric)) for split in SPLITS]
                    if any(p is None for p in parts):
                        continue
                    (tr, td), (dr, dd) = parts
                    row = dict(model=model, benchmark=benchmark, method=method, metric=metric,
                               n_train=tr['n'], n_dev=dr['n'], n_train_total=128, n_dev_total=32,
                               diagnostic_only=benchmark == 'alpaca',
                               direction='dev minus train', score_unit='points on metric times 100')
                    for name in td.keys() & dd.keys():
                        draws = dd[name] - td[name]
                        low, high = np.quantile(draws, [.025, .975])
                        row[name + '_dev_minus_train'] = dr[name + '_estimate'] - tr[name + '_estimate']
                        row[name + '_dev_minus_train_ci_lower'] = float(low)
                        row[name + '_dev_minus_train_ci_upper'] = float(high)
                    gaps.append(row)

    report = {'schema': 1, 'complete': not pending, 'bootstrap_replicates': NBOOT,
              'ci_note': CI_NOTE, 'limitations': LIMITATIONS,
              'absolute_scores': absolute, 'paired_comparisons': paired,
              'train_dev_protection_gaps': gaps, 'audit': audit}
    dump(out / 'independent_audit.json', audit)
    dump(out / 'analysis.json', report)
    for name, records in [('absolute_scores', absolute), ('paired_comparisons', paired), ('train_dev_protection_gaps', gaps)]:
        csvwrite(out / (name + '.csv'), records)
    print(json.dumps({'complete': not pending, 'audited': len(audit_files), 'pending': len(pending),
                      'absolute': len(absolute), 'paired': len(paired), 'gaps': len(gaps), 'out': str(out)}))
    assert allow_partial or not pending, f'{len(pending)} prediction files still pending'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=DEFAULT)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check()))
    else:
        run(args.base, args.allow_partial, args.audit_only)
