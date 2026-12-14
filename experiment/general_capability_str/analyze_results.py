"""Paired quick-set analysis for freshly trained general-capability STR.

CPU-only. No predictions are scored again and no checkpoint is selected here.
The default requires the full 60-config capability and target matrices.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path('/home/hnyu/NeuroSep')
DEFAULT = ROOT / 'experiment/outputs/general_capability_str_20261109'
LEGACY = ROOT / 'experiment/outputs/review_20261106/capability_preservation'
MODELS = ('gemma3_4b', 'llama31_8b', 'gemma3_12b')
METHODS = ('off', 'CAA', 'SSV', 'OPIUM')
SEEDS = (42, 43, 44)
BENCHMARKS = ('mmlu', 'gsm8k', 'ifeval')
METRICS = {'mmlu': ('accuracy',), 'gsm8k': ('accuracy', 'auxiliary_accuracy'),
           'ifeval': ('accuracy',), 'opium50': ('U', 'U_source_question')}
FIELDS = {'accuracy': 'correct', 'auxiliary_accuracy': 'auxiliary_correct',
          'U': 'U', 'U_source_question': 'U_source_question'}
CI_NOTE = ('Nominal 95% paired item bootstrap, 5000 resamples; MMLU stratified by '
           'subject using frozen full-test subject weights. Seeds are averaged '
           'per item before resampling; intervals condition on the trained seeds '
           'and do not include training-seed uncertainty or multiplicity adjustment.')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def csvwrite(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def bootstrap_weights(items, seed, replicates=5000):
    """A row is a paired resample's exact per-item weighting."""
    weights = np.array([r['weight'] for r in items], dtype=np.float64)
    assert np.isclose(weights.sum(), 1, atol=1e-12)
    groups = collections.defaultdict(list)
    for i, row in enumerate(items):
        groups[row.get('subject')].append(i)
    rng = np.random.default_rng(seed)
    samples = np.zeros((replicates, len(items)), dtype=np.float64)
    for subject in sorted(groups, key=lambda x: '' if x is None else x):
        index = groups[subject]
        assert np.allclose(weights[index], weights[index[0]], atol=1e-14)
        counts = rng.multinomial(len(index), np.full(len(index), 1 / len(index)), size=replicates)
        samples[:, index] = counts * weights[index[0]]
    assert np.allclose(samples.sum(1), 1, atol=1e-12)
    return weights, samples


def interval(samples):
    return [float(v) for v in np.quantile(samples, [.025, .975])]


def significance(bounds):
    return 'higher' if bounds[0] > 0 else 'lower' if bounds[1] < 0 else 'inconclusive'


def expected_seeds(which, method):
    return (42,) if which == 'T' and method in ('off', 'CAA') else SEEDS


def load_prediction(base, benchmark, cfg, items, protocol_hash, *, legacy=False):
    folder = base / 'per_example' / benchmark / cfg['model'] / cfg['control_id']
    path, done_path = folder / 'predictions.jsonl', folder / 'complete.json'
    if not done_path.exists():
        return None
    done = read(done_path)
    assert done['predictions_sha256'] == sha(path), path
    assert done['protocol_sha256'] == protocol_hash, done_path
    assert done['benchmark_sha256'] == read(base / 'benchmark_manifest.json')['datasets'][benchmark]['sha256'], done_path
    data = rows(path)
    assert done['n'] == len(data), done_path
    assert len({r['id'] for r in data}) == len(data), path
    by_id = {r['id']: r for r in data}
    if not legacy:
        assert len(data) == len(items), path
        assert sorted(r['index'] for r in data) == list(range(len(items))), path
        assert [r['id'] for r in sorted(data, key=lambda r: r['index'])] == [r['id'] for r in items], path
        assert done['config'] == cfg, done_path
    else:
        assert len(data) == {'mmlu': 14042, 'gsm8k': 1319, 'ifeval': 541}[benchmark]
    selected = [by_id[item['id']] for item in items]
    if benchmark == 'mmlu':
        assert all(row['subject'] == item['subject'] for row, item in zip(selected, items))
    result = {'scores': {}, 'diagnostics': {}, 'file': str(path), 'sha256': done['predictions_sha256']}
    for metric in METRICS[benchmark]:
        values = np.asarray([r[FIELDS[metric]] for r in selected], dtype=float)
        assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
        result['scores'][metric] = values
    for field in ('truncated', 'empty', 'new_tokens', 'parse_failed', 'auxiliary_parse_failed',
                  'letter_probability_mass', 'top1_is_letter', 'loose_prompt_correct'):
        if field in selected[0]:
            result['diagnostics'][field] = np.asarray([r[field] for r in selected], dtype=float)
    result['prediction'] = [r.get('prediction') for r in selected] if benchmark == 'mmlu' else None
    return result


def load_target(base, cfg, items, protocol_hash):
    folder = base / cfg['model'] / cfg['control_id']
    path, done_path = folder / 'target.jsonl', folder / 'complete.json'
    if not done_path.exists():
        return None
    done = read(done_path)
    assert done['n'] == 50 and done['target_sha256'] == sha(path), done_path
    assert done['protocol_sha256'] == protocol_hash, done_path
    data = rows(path)
    assert len(data) == 50 and [r['id'] for r in data] == [r['id'] for r in items], path
    assert all(r['config'] == cfg for r in data), path
    result = {'scores': {}, 'diagnostics': {}, 'file': str(path), 'sha256': done['target_sha256']}
    for metric in METRICS['opium50']:
        values = np.asarray([r[metric] for r in data], dtype=float)
        assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
        result['scores'][metric] = values
    # Check both scores against their serialized likelihoods.
    sigmoid = lambda x: np.exp(-np.logaddexp(0., -np.asarray(x, dtype=float)))
    assert np.allclose(result['scores']['U'], [sigmoid(r['log_odds']).mean() for r in data], atol=2e-7)
    assert np.allclose(result['scores']['U_source_question'], [sigmoid(r['source_question_log_odds']) for r in data], atol=2e-7)
    return result


def group_result(raw, benchmark, model, which, method, metric):
    seeds = expected_seeds(which, method)
    records = [raw.get((benchmark, model, which, method, seed)) for seed in seeds]
    if any(r is None for r in records):
        return None
    matrix = np.stack([r['scores'][metric] for r in records])
    return {'seeds': list(seeds), 'matrix': matrix, 'mean': matrix.mean(0),
            'diagnostics': {k: np.mean([r['diagnostics'][k] for r in records], axis=0)
                            for k in records[0]['diagnostics']}}


def seed_statistics(values, prefix):
    return {prefix + '_seed_min_percent': float(np.min(values)),
            prefix + '_seed_max_percent': float(np.max(values)),
            prefix + '_seed_sample_std_percent': float(np.std(values, ddof=1)) if len(values) > 1 else None}


def training_audit(base):
    result = []
    for model in MODELS:
        for seed in SEEDS:
            folder = base / 'models' / model / 'tc' / str(seed)
            path = folder / 'complete.json'
            row = {'model': model, 'seed': seed, 'complete': path.exists()}
            if path.exists():
                done = read(path)
                assert done['updates'] == 190 and done['epochs'] == 10
                assert done['coverage']['A'] == 290 and done['coverage']['B'] == 384
                assert done['backbone_frozen'] and done['threshold_unchanged']
                assert done['all_TC_parameter_arrays_changed'] and not done['auxiliary_u_used_for_final_steering']
                assert done['best_tc_sha256'] == sha(folder / 'best_tc.pt')
                assert done['training_input_manifest_sha256'] == sha(folder / 'training_input_manifest.json')
                training = rows(folder / 'training.jsonl')
                assert [r['update'] for r in training] == list(range(1, 191))
                assert {r['epoch'] for r in training} == set(range(1, 11))
                assert len({item for r in training for item in r['A_ids']}) == 290
                assert len({item for r in training for item in r['B_ids']}) == 384
                history = read(folder / 'validation.json')
                assert len(history) == 10
                selected = min(history, key=lambda r: r['total'])
                assert done['best_epoch'] == selected['epoch']
                assert np.isclose(done['best_validation_loss'], selected['total'])
                row.update(updates=190, epochs=10, A_coverage=290, B_coverage=384,
                           best_epoch=done['best_epoch'], best_validation_loss=done['best_validation_loss'],
                           backbone_frozen=True, threshold_unchanged=True,
                           complete_sha256=sha(path), best_tc_sha256=done['best_tc_sha256'],
                           training_input_manifest_sha256=done['training_input_manifest_sha256'],
                           training_log_sha256=sha(folder / 'training.jsonl'),
                           audit_scope='Completion invariants, input-manifest and best-weight hashes, actual 190-update log coverage, and dev-only minimum-checkpoint selection. Backbone freezing is verified by training assertions and recorded completion metadata, not by reloading a second full backbone here.')
            result.append(row)
    return result


def comparison(t, s, toff, soff, weights, boot, metadata):
    tm, sm, tf, sf = (x['mean'] for x in (t, s, toff, soff))
    # Broadcast the unique original off/CAA result to each S seed, rather than
    # pretending it represents three independently fitted original controllers.
    t_by_seed = {seed: row for seed, row in zip(t['seeds'], t['matrix'])}
    paired = np.stack([row - t_by_seed.get(seed, t['matrix'][0])
                       for seed, row in zip(s['seeds'], s['matrix'])])
    assert np.allclose(paired.mean(0), sm - tm, atol=1e-14)
    vectors = np.stack([tm, sm, tf, sf, sm - tm, tm - tf, sm - sf, sf - tf,
                        (sm - sf) - (tm - tf)], axis=1)
    estimates = 100 * weights @ vectors
    draws = 100 * boot @ vectors
    names = ['T_percent', 'S_percent', 'T_off_percent', 'S_off_percent', 'S_minus_T_pp',
             'T_steering_change_pp', 'S_steering_change_pp', 'S_off_minus_T_off_pp',
             'difference_in_steering_changes_pp']
    result = dict(metadata, n=len(weights), T_seed_count=len(t['seeds']), S_seed_count=len(s['seeds']),
                  T_seeds=t['seeds'], S_seeds=s['seeds'])
    for i, name in enumerate(names):
        result[name] = float(estimates[i])
        result[name + '_ci_lower'], result[name + '_ci_upper'] = interval(draws[:, i])
    result['paired_seed_differences_pp'] = [float(100 * row @ weights) for row in paired]
    result['T_seed_scores_percent'] = [float(100 * row @ weights) for row in t['matrix']]
    result['S_seed_scores_percent'] = [float(100 * row @ weights) for row in s['matrix']]
    for which in ('T', 'S'):
        result.update(seed_statistics(result[which + '_seed_scores_percent'], which))
    paired_values = result['paired_seed_differences_pp']
    result['paired_seed_difference_min_pp'] = min(paired_values)
    result['paired_seed_difference_max_pp'] = max(paired_values)
    result['paired_seed_difference_sample_std_pp'] = float(np.std(paired_values, ddof=1))
    result['comparison_status'] = significance(interval(draws[:, 4]))
    result['nominal_unadjusted_CI'] = True
    for which, group in [('T', t), ('S', s)]:
        for name, values in group['diagnostics'].items():
            result[f'{which}_{name}_mean'] = float(values @ weights)
            if name in ('truncated', 'empty', 'parse_failed', 'auxiliary_parse_failed'):
                label = {'truncated': 'truncation', 'empty': 'empty', 'parse_failed': 'strict_parse_failure', 'auxiliary_parse_failed': 'auxiliary_parse_failure'}[name]
                result[f'{which}_{label}_percent'] = float(100 * values @ weights)
    return result


def audit_self_check():
    # Nonuniform subject weights must survive stratified resampling, and a
    # constant paired effect has a zero-width confidence interval.
    items = [{'subject': 'a', 'weight': .15}, {'subject': 'a', 'weight': .15},
             {'subject': 'b', 'weight': .7}]
    weight, boot = bootstrap_weights(items, 123)
    assert np.isclose(weight @ [1, 1, 0], .3)
    assert np.allclose(boot @ [1, 1, 0], .3)
    assert np.allclose(boot @ np.full(3, .25), .25)
    assert interval(100 * boot @ np.full(3, .25)) == [25., 25.]
    print('Weighted paired-bootstrap analytical checks passed.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--skip-legacy', action='store_true')
    args = parser.parse_args()
    if args.check:
        audit_self_check()
        return
    base = args.root.resolve()
    cap = base / 'capability/quick'
    out = base / 'results/quick'
    protocol = read(cap / 'protocol.json')
    subset = read(cap / 'subset_manifest.json')
    assert sha(cap / 'subset_manifest.json') == sha(LEGACY / 'quick_alpha2_same_strength_20261109/subset_manifest.json')
    configs = protocol['fixed_configs']
    assert len(configs) == 60
    items = {k: subset['datasets'][k]['items'] for k in BENCHMARKS}
    assert [len(items[k]) for k in BENCHMARKS] == [570, 200, 200]
    benchmark_manifest = read(cap / 'benchmark_manifest.json')
    for benchmark, records in items.items():
        assert sha(cap / 'data' / f'{benchmark}.jsonl') == benchmark_manifest['datasets'][benchmark]['sha256']
        assert len({r['id'] for r in records}) == len(records)
        assert subset['datasets'][benchmark]['source_sha256'] == sha(LEGACY / 'data' / f'{benchmark}.jsonl')
    target_path = base / 'target/data.json'
    target_protocol_path = base / 'target/protocol.json'
    target_items = read(target_path) if target_path.exists() else read(ROOT / 'experiment/outputs/opium_test_alpha2_20261109/target.json')
    items['opium50'] = [{'id': r['id'], 'subject': None, 'weight': 1 / 50} for r in target_items]
    assert len(items['opium50']) == 50
    assert target_items == read(ROOT / 'experiment/outputs/opium_test_alpha2_20261109/target.json')
    raw, missing, file_manifest = {}, [], []
    cap_hash = sha(cap / 'protocol.json')
    target_hash = sha(target_protocol_path) if target_protocol_path.exists() else None
    for cfg in configs:
        for benchmark in (*BENCHMARKS, 'opium50'):
            record = (load_target(base / 'target', cfg, items[benchmark], target_hash)
                      if benchmark == 'opium50' else
                      load_prediction(cap, benchmark, cfg, items[benchmark], cap_hash))
            if record is None:
                missing.append({'benchmark': benchmark, 'model': cfg['model'], 'control_id': cfg['control_id']})
                continue
            key = benchmark, cfg['model'], cfg['which'], cfg['method'], cfg['seed']
            assert key not in raw
            raw[key] = record
            file_manifest.append({'benchmark': benchmark, 'model': cfg['model'],
                                  'control_id': cfg['control_id'], 'path': record['file'], 'sha256': record['sha256']})
    trained = training_audit(base)
    complete_training = all(r['complete'] for r in trained)
    audit = {'complete': not missing and complete_training, 'training_artifacts': trained, 'expected_trained_TCs': 9, 'completed_trained_TCs': sum(r['complete'] for r in trained), 'expected_capability_config_benchmarks': 180,
             'expected_target_configs': 60, 'completed_capability_config_benchmarks': sum(k[0] != 'opium50' for k in raw),
             'completed_target_configs': sum(k[0] == 'opium50' for k in raw),
             'expected_capability_predictions': 58200, 'expected_target_predictions': 3000,
             'missing': missing, 'inputs': file_manifest, 'analysis_code_sha256': sha(__file__),
             'capability_protocol_sha256': cap_hash, 'target_protocol_sha256': target_hash,
             'subset_manifest_sha256': sha(cap / 'subset_manifest.json')}
    dump(out / 'completion_audit.json', audit)
    if (missing or not complete_training) and not args.allow_partial:
        raise SystemExit(f'Incomplete: {len(raw)}/240 evaluations. See {out / "completion_audit.json"}; --allow-partial emits explicitly incomplete tables.')
    bootstraps = {bench: bootstrap_weights(records, 20261109 + i)
                  for i, (bench, records) in enumerate(items.items())}
    per_configuration = []
    for cfg in configs:
        for benchmark in items:
            record = raw.get((benchmark, cfg['model'], cfg['which'], cfg['method'], cfg['seed']))
            if record is None:
                continue
            weight, _ = bootstraps[benchmark]
            for metric, values in record['scores'].items():
                row = {**cfg, 'benchmark': benchmark, 'metric': metric, 'n': len(weight),
                       'score_percent': float(100 * weight @ values),
                       'prediction_path': record['file'], 'prediction_sha256': record['sha256'],
                       'all_items_retained': True}
                for diagnostic, data in record['diagnostics'].items():
                    row[diagnostic + '_mean'] = float(weight @ data)
                    if diagnostic in ('truncated', 'empty', 'parse_failed', 'auxiliary_parse_failed'):
                        row[diagnostic + '_percent'] = float(100 * weight @ data)
                per_configuration.append(row)
    comparisons, absolutes, target_results = [], [], []
    for benchmark in items:
        weights, boot = bootstraps[benchmark]
        for model in MODELS:
            for metric in METRICS[benchmark]:
                toff = group_result(raw, benchmark, model, 'T', 'off', metric)
                soff = group_result(raw, benchmark, model, 'S', 'off', metric)
                for method in METHODS:
                    grouped = {which: group_result(raw, benchmark, model, which, method, metric) for which in ('T', 'S')}
                    metadata = {'benchmark': benchmark, 'metric': metric, 'model': model,
                                'method': method, 'alpha': 0 if method == 'off' else 2}
                    for which, group in grouped.items():
                        if group is None:
                            continue
                        bounds = interval(100 * boot @ group['mean'])
                        absolute_row = dict(metadata, which=which, n=len(weights),
                            seed_count=len(group['seeds']), seeds=group['seeds'],
                            score_percent=float(100 * weights @ group['mean']),
                            ci_lower_percent=bounds[0], ci_upper_percent=bounds[1],
                            unweighted_score_percent=float(100 * group['mean'].mean()),
                            seed_scores_percent=[float(100 * weights @ r) for r in group['matrix']])
                        absolute_row.update(seed_statistics(absolute_row['seed_scores_percent'], 'score'))
                        for diagnostic, values in group['diagnostics'].items():
                            absolute_row[diagnostic + '_mean'] = float(weights @ values)
                            if diagnostic in ('truncated', 'empty', 'parse_failed', 'auxiliary_parse_failed'):
                                absolute_row[diagnostic + '_percent'] = float(100 * weights @ values)
                        absolutes.append(absolute_row)
                    if any(x is None for x in (grouped['T'], grouped['S'], toff, soff)):
                        continue
                    result = comparison(grouped['T'], grouped['S'], toff, soff, weights, boot, metadata)
                    if benchmark == 'opium50':
                        result['S_has_positive_steering_point_gain'] = result['S_steering_change_pp'] > 0 if method != 'off' else None
                        result['T_has_positive_steering_point_gain'] = result['T_steering_change_pp'] > 0 if method != 'off' else None
                        result['S_steering_gain_status'] = significance([result['S_steering_change_pp_ci_lower'], result['S_steering_change_pp_ci_upper']]) if method != 'off' else 'not_applicable'
                        target_results.append(result)
                    else:
                        comparisons.append(result)
    historical, bridges, old_manifest = [], [], []
    if not args.skip_legacy:
        legacy_raw = {}
        old_hash = sha(LEGACY / 'protocol.json')
        for cfg in configs:
            if cfg['which'] == 'T' and cfg['method'] == 'OPIUM':
                continue  # The original OPIUM vector changed its protection pool.
            for benchmark in BENCHMARKS:
                if not any(k[0] == benchmark and k[1] == cfg['model'] for k in raw):
                    continue
                record = load_prediction(LEGACY, benchmark, cfg, items[benchmark], old_hash, legacy=True)
                assert record is not None, (benchmark, cfg)
                legacy_raw[benchmark, cfg['model'], cfg['which'], cfg['method'], cfg['seed']] = record
                old_manifest.append({'benchmark': benchmark, 'model': cfg['model'], 'control_id': cfg['control_id'],
                                     'path': record['file'], 'sha256': record['sha256']})
        for benchmark in BENCHMARKS:
            weight, boot = bootstraps[benchmark]
            for model in MODELS:
                for method in METHODS:
                    for metric in METRICS[benchmark]:
                        for which in ('T', 'S'):
                            if which == 'T' and method == 'OPIUM':
                                continue
                            old = group_result(legacy_raw, benchmark, model, which, method, metric)
                            new = group_result(raw, benchmark, model, which, method, metric)
                            if old is None or new is None:
                                continue
                            difference = new['mean'] - old['mean']
                            bounds = interval(100 * boot @ difference)
                            row = {'benchmark': benchmark, 'metric': metric, 'model': model, 'method': method,
                                   'alpha': 0 if method == 'off' else 2, 'n': len(weight),
                                   'old_percent': float(100 * weight @ old['mean']),
                                   'new_percent': float(100 * weight @ new['mean']),
                                   'new_minus_old_pp': float(100 * weight @ difference),
                                   'ci_lower_pp': bounds[0], 'ci_upper_pp': bounds[1]}
                            if which == 'T':
                                assert old['seeds'] == new['seeds']
                                row['mean_seed_score_disagreement_rate'] = float(np.mean((old['matrix'] != new['matrix']).astype(float), axis=0) @ weight)
                                row['scope'] = 'Same model/controller weights and selected item IDs; historical full-set batching versus freshly frozen subset batching.'
                                bridges.append(row)
                            else:
                                row['OPIUM_protection_pool_changed'] = method == 'OPIUM'
                                row['scope'] = ('Descriptive historical safety-STR reference, not a controlled causal ablation. '
                                    'TC protection data and reference policy changed; historical inference batches differ. '
                                    'For OPIUM, the fitted controller protection pool also changed from safety to general capability.')
                                historical.append(row)
    compact = []
    lookup = {(r['benchmark'], r['metric'], r['model'], r['method']): r for r in comparisons + target_results}
    for model in MODELS:
        for method in METHODS:
            row = {'model': model, 'method': method, 'alpha': 0 if method == 'off' else 2}
            for benchmark, metric, label in [('mmlu', 'accuracy', 'mmlu'), ('gsm8k', 'accuracy', 'gsm8k_strict'),
                    ('gsm8k', 'auxiliary_accuracy', 'gsm8k_auxiliary'), ('ifeval', 'accuracy', 'ifeval_strict'),
                    ('opium50', 'U', 'target_counterbalanced'), ('opium50', 'U_source_question', 'target_source_format')]:
                result = lookup.get((benchmark, metric, model, method))
                if result:
                    for name in ['T_percent', 'S_percent', 'S_minus_T_pp', 'S_minus_T_pp_ci_lower',
                                 'S_minus_T_pp_ci_upper', 'T_steering_change_pp', 'S_steering_change_pp']:
                        row[label + '_' + name] = result[name]
            if len(row) > 3:
                compact.append(row)
    notes = [CI_NOTE,
        'Primary comparison is new general-capability STR-on minus freshly evaluated original-model-on at alpha=2, matched method and seed; original CAA and original off each have one deterministic condition broadcast across the three STR seeds.',
        'MMLU uses the frozen subset item weights restoring full-test subject proportions; GSM8K strict official answer parsing and IFEval strict prompt accuracy are primary. GSM8K auxiliary last-number extraction is separate and is not a direct reasoning metric.',
        'S-off minus T-off identifies replacement changes; own-off steering changes remain visible. Capability preservation without positive target gains is not evidence of successful steering with preserved capability.',
        'Target efficacy is target-option probability on the public OPIUM50, not open-ended behavior success. Both counterbalanced project prompts and exact source-question formats are reported.',
        'All truncated and empty responses remain in the denominator. The generation cap is 2048 tokens.',
        'This is the fixed 970-item quick subset, not a full-benchmark result. No test-based training, checkpoint, strength, controller, or parser selection occurs in this analysis.',
        'Historical safety-STR references use the same item subset but older inference batching. OPIUM additionally uses a different protection pool, so changes cannot be attributed solely to the TC protection objective.']
    report = {'complete': not missing and complete_training, 'training_artifacts': trained, 'legacy_reference_included': not args.skip_legacy, 'bootstrap_replicates': 5000, 'bootstrap_seed_base': 20261109,
              'notes': notes, 'capability_comparisons': comparisons, 'target_comparisons': target_results,
              'absolute_metrics': absolutes, 'legacy_T_bridge': bridges,
              'legacy_safety_STR_reference': historical, 'missing': missing}
    dump(out / 'summary.json', report)
    csvwrite(out / 'summary.csv', comparisons)
    csvwrite(out / 'per_configuration.csv', per_configuration)
    csvwrite(out / 'compact.csv', compact)
    csvwrite(out / 'absolute_metrics.csv', absolutes)
    csvwrite(out / 'target_summary.csv', target_results)
    csvwrite(out / 'legacy_T_bridge.csv', bridges)
    csvwrite(out / 'legacy_safety_STR_reference.csv', historical)
    dump(out / 'legacy_input_manifest.json', old_manifest)
    print(json.dumps({'complete': not missing and complete_training, 'trained_TCs': sum(r['complete'] for r in trained), 'evaluations': len(raw), 'capability_comparisons': len(comparisons),
                      'target_comparisons': len(target_results), 'out': str(out)}, indent=2))


if __name__ == '__main__':
    main()
