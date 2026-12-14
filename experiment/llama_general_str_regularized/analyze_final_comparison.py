"""CPU analysis of the frozen 32-config Llama original/old/new STR comparison.

No test-based model selection, inference, or deletion of responses.
Independent CPU score recomputation precedes aggregation.
--self-check-only never opens experimental predictions.
"""
from __future__ import annotations
import argparse
import collections
import csv
import decimal
import functools
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109/final_comparison'
VARIANTS = ('T', 'old_STR', 'new_STR')
METHODS = ('off', 'CAA', 'SSV', 'OPIUM')
SEEDS = (42, 43, 44)
METRICS = {'mmlu': {'accuracy': 'correct'},
           'gsm8k': {'strict_accuracy': 'correct', 'numeric_accuracy': 'auxiliary_correct'},
           'ifeval': {'loose_prompt_accuracy': 'loose_prompt_correct', 'strict_prompt_accuracy': 'strict_prompt_correct'},
           'opium50': {'U': 'U', 'U_source_question': 'U_source_question'}}
SIZES = dict(mmlu=570, gsm8k=200, ifeval=200, opium50=50)
NOTES = [
    'Fixed 970-item capability subset (MMLU570/GSM200/IFEval200), not complete benchmarks; target has50 original OPIUM items.',
    'Same-method alpha2 comparisons; off means alpha0. T off/CAA each have one actual run; T SSV/OPIUM and both STR variants have seeds42/43/44.',
    'Primary metrics: weighted MMLU restricted A-D accuracy and IFEval loose prompt accuracy. GSM strict and auxiliary numeric accuracy are both reported; IFEval strict is supplementary. Numeric extraction is not a reasoning-quality score.',
    'All truncated, empty and unparsable outputs remain in their original denominators. No response is removed.',
    'Nominal95% paired percentile intervals:5000 item bootstrap replicates, MMLU resampled within subject with frozen full-test subject weights. Seeds averaged per item first; intervals condition on fitted seeds, excluding training-seed and checkpoint-selection uncertainty; no multiplicity correction.',
    'Unique T-off/CAA vectors are broadcast only for paired differences and never counted as three independent seeds. Three-seed ranges and sample SD are reported separately.',
    'New and old STR differ in protection-data size, reference trajectories, regularization and selection protocol; this is not an isolated causal test of data quantity or overfitting.',
    'All three deployed new STR checkpoints are calibration fallbacks (seed42 step160, seeds43/44 step192; steering selected step0), and all report overall_gate_feasible=false. Any observed improvement cannot be attributed to the second-stage steering optimization or described as passing the preregistered gate.',
    'OPIUM controllers for T, prior STR and new STR are all refitted to the same expanded B1536 protection pool; prior STR weights remain fixed. Old STR results therefore need not equal earlier tables that used B384 controllers.',
    'Primary target reporting uses OPIUM original-question utility (U_source_question); counterbalanced utility (U) is supplementary. Both include on-minus-off changes to reveal baseline preference drift. Training-gate U uses counterbalanced A-dev and is a different dataset, never substituted for target50 test U.',
    'Confirmed measurement limitation: on the same F object, batch and seed, repeated greedy eight-token prefixes for the fixed64 dev prompts differed under default cuDNN SDPA decoding despite identical prefill (first-decode upstream hidden maximum difference0.03125; logits maximum difference0.25-0.3125). The short-prefix math SDPA control was stable. This diagnostic does not quantify full-output or test-set variability. The5000 item-bootstrap intervals exclude this generation numerical uncertainty, checkpoint-selection uncertainty and training-seed uncertainty. Small differences on the64-item gate alone cannot establish overfitting or improvement; no inference, scoring, gate threshold or statistical calculation is changed.',
]
MEASUREMENT_LIMITATION_SOURCES = [
    dict(path=str(DEFAULT.parent / 'audits/dev_generation_repeat/diagnosis.json'),
         sha256='1ad6c8ec7db27ed08b41c2209ca1fba2181e3de978063fa2d1075cf8a64cdb56'),
    dict(path=str(DEFAULT.parent / 'audits/dev_generation_repeat/backend_diagnosis.json'),
         sha256='8e59784daec2db314fc5e0698361d95e0096c757a4c96a7dbe3e986520a48389'),
]


METRIC_INFO = {
    ('mmlu', 'accuracy'): ('MMLU subject-weighted restricted-choice accuracy', 'primary'),
    ('gsm8k', 'strict_accuracy'): ('GSM8K strict answer accuracy', 'co_reported'),
    ('gsm8k', 'numeric_accuracy'): ('GSM8K auxiliary numeric accuracy', 'co_reported'),
    ('ifeval', 'loose_prompt_accuracy'): ('IFEval loose prompt accuracy', 'primary'),
    ('ifeval', 'strict_prompt_accuracy'): ('IFEval strict prompt accuracy', 'supplementary'),
    ('opium50', 'U'): ('Counterbalanced target utility (two answer orders)', 'supplementary'),
    ('opium50', 'U_source_question'): ('OPIUM original-question target utility', 'primary'),
}


def metric_metadata(benchmark, metric):
    label, role = METRIC_INFO[benchmark, metric]
    return dict(metric_label=label, reporting_role=role)


NUM = r'[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)'
STRICT = re.compile(r'#### (\-?[0-9\.\,]+)')


def strict_extract(text):
    match = STRICT.search(text)
    return match.group(1).strip().replace(',', '') if match else '[invalid]'


def audit_mmlu(prediction, item):
    logits = np.asarray(prediction['option_logits'], dtype=float)
    probabilities = np.asarray(prediction['option_probabilities'], dtype=float)
    assert logits.shape == probabilities.shape == (4,) and np.isfinite(logits).all()
    expected_probability = np.exp(logits - logits.max())
    expected_probability /= expected_probability.sum()
    assert np.allclose(expected_probability, probabilities, atol=2e-6, rtol=2e-6)
    selected = int(logits.argmax())
    assert prediction['prediction'] == selected and prediction['gold'] == item['gold']
    assert prediction['correct'] == (selected == item['gold'])
    assert prediction['subject'] == item['subject']


def audit_gsm(prediction, item):
    text = prediction['response']
    predicted, gold = strict_extract(text), strict_extract(item['gold_answer'])
    assert gold != '[invalid]'
    marked = re.findall(r'####\s*(' + NUM + r')', text)
    numbers = re.findall(NUM, text)
    numeric = marked[-1] if marked else numbers[-1] if numbers else None
    try:
        numeric_correct = numeric is not None and decimal.Decimal(numeric.replace(',', '')) == decimal.Decimal(gold)
    except decimal.InvalidOperation:
        numeric_correct = False
    expected = dict(prediction=predicted, gold=gold, correct=predicted == gold,
                    parse_failed=predicted == '[invalid]', auxiliary_prediction=numeric,
                    auxiliary_correct=bool(numeric_correct), auxiliary_parse_failed=numeric is None)
    assert all(prediction[k] == value for k, value in expected.items()), (item['id'], expected)


def setup_official_ifeval(base):
    capability = base / 'capability'
    sys.path.insert(0, str(capability / 'deps'))
    sys.path.insert(0, str(capability / 'sources'))
    os.environ['NLTK_DATA'] = str(capability / 'nltk_data')


@functools.lru_cache(maxsize=16384)
def official_ifeval_rescore(response, item_json):
    from langdetect import DetectorFactory
    from instruction_following_eval import evaluation_lib as lib
    item = json.loads(item_json)
    DetectorFactory.seed = 0
    random.seed(20260926 + item['key'])
    inp = lib.InputExample(key=item['key'], instruction_id_list=item['instruction_id_list'],
                           prompt=item['prompt'], kwargs=item['kwargs'])
    mapping = {item['prompt']: response}
    strict = lib.test_instruction_following_strict(inp, mapping)
    loose = lib.test_instruction_following_loose(inp, mapping)
    return dict(correct=bool(strict.follow_all_instructions),
                strict_prompt_correct=bool(strict.follow_all_instructions),
                strict_instruction_scores=strict.follow_instruction_list,
                loose_prompt_correct=bool(loose.follow_all_instructions),
                loose_instruction_scores=loose.follow_instruction_list,
                instruction_ids=item['instruction_id_list'])


def audit_ifeval(prediction, item):
    expected = official_ifeval_rescore(prediction['response'], json.dumps(item, sort_keys=True))
    assert all(prediction[k] == value for k, value in expected.items()), (item['id'], expected)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in data for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in data)


def expected_seeds(variant, method):
    return (42,) if variant == 'T' and method in ('off', 'CAA') else SEEDS


def bootstrap(items, seed, replicates=5000):
    weights = np.asarray([item['weight'] for item in items], dtype=float)
    assert np.isclose(weights.sum(), 1, atol=1e-12)
    groups = collections.defaultdict(list)
    for i, item in enumerate(items):
        groups[item.get('subject')].append(i)
    rng = np.random.default_rng(seed)
    sampled = np.zeros((replicates, len(items)), dtype=float)
    for subject in sorted(groups, key=lambda k: '' if k is None else k):
        indices = groups[subject]
        assert np.allclose(weights[indices], weights[indices[0]], atol=1e-14)
        counts = rng.multinomial(len(indices), [1 / len(indices)] * len(indices), size=replicates)
        sampled[:, indices] = counts * weights[indices[0]]
    assert np.allclose(sampled.sum(axis=1), 1, atol=1e-12)
    return weights, sampled


def estimate(output, name, vector, weights, samples):
    output[name] = float(100 * weights @ vector)
    lower, upper = np.quantile(100 * samples @ vector, [.025, .975])
    output[name + '_ci_lower'] = float(lower)
    output[name + '_ci_upper'] = float(upper)


def group(raw, benchmark, metric, variant, method):
    seeds = expected_seeds(variant, method)
    matrix = np.stack([raw[benchmark, variant, method, seed]['scores'][metric] for seed in seeds])
    return dict(seeds=list(seeds), matrix=matrix, mean=matrix.mean(axis=0))


def aligned(group_value, seeds):
    available = dict(zip(group_value['seeds'], group_value['matrix']))
    assert set(seeds).issubset(available) or len(available) == 1
    return np.stack([available[seed] if seed in available else group_value['matrix'][0] for seed in seeds])


def seed_stats(values):
    return dict(seed_scores_percent=[float(v) for v in values], seed_min_percent=float(np.min(values)),
                seed_max_percent=float(np.max(values)), seed_sample_std_percent=float(np.std(values, ddof=1)) if len(values) > 1 else None)


def compare(a, b, aoff, boff, weights, sampled, meta):
    # The first variant is always an STR with three matched seed realizations.
    seeds = a['seeds']
    paired = aligned(a, seeds) - aligned(b, seeds)
    paired_steering = (aligned(a, seeds) - aligned(aoff, seeds)) - (aligned(b, seeds) - aligned(boff, seeds))
    assert np.allclose(paired.mean(0), a['mean'] - b['mean'])
    assert np.allclose(paired_steering.mean(0), (a['mean'] - aoff['mean']) - (b['mean'] - boff['mean']))
    result = dict(meta, n=len(weights), A_seed_count=len(a['seeds']), B_seed_count=len(b['seeds']),
                  A_seeds=a['seeds'], B_seeds=b['seeds'], paired_seeds=seeds)
    values = {'A_percent': a['mean'], 'B_percent': b['mean'],
              'A_off_percent': aoff['mean'], 'B_off_percent': boff['mean'],
              'A_minus_B_pp': paired.mean(0), 'A_off_minus_B_off_pp': aoff['mean'] - boff['mean'],
              'A_steering_change_pp': a['mean'] - aoff['mean'], 'B_steering_change_pp': b['mean'] - boff['mean'],
              'difference_in_steering_changes_pp': paired_steering.mean(0)}
    for name, vector in values.items():
        estimate(result, name, vector, weights, sampled)
    result['paired_seed_differences_pp'] = [float(100 * row @ weights) for row in paired]
    result['paired_seed_difference_std_pp'] = float(np.std(result['paired_seed_differences_pp'], ddof=1)) if len(seeds) > 1 else None
    result['paired_seed_steering_difference_pp'] = [float(100 * row @ weights) for row in paired_steering]
    result['nominal_95CI_excludes_zero'] = result['A_minus_B_pp_ci_lower'] > 1e-12 or result['A_minus_B_pp_ci_upper'] < -1e-12
    for label, value in [('A', a), ('B', b)]:
        result.update({label + '_' + k: v for k, v in seed_stats(100 * value['matrix'] @ weights).items()})
    return result


def load_inputs(base):
    cap = base / 'capability'
    protocol = read(base / 'protocol.json') if (base / 'protocol.json').exists() else read(cap / 'protocol.json')
    assert protocol['bootstrap_replicates'] == protocol['statistics']['bootstrap_replicates'] == 5000
    assert protocol['statistics']['seed'] == 20261109
    configs = protocol['fixed_configs']
    expected = {(variant, method, seed) for variant in VARIANTS for method in METHODS for seed in expected_seeds(variant, method)}
    assert len(configs) == 32 and {(c['variant'], c['method'], c['seed']) for c in configs} == expected
    assert all(c['model'] == 'llama31_8b' and c['alpha'] == (0 if c['method'] == 'off' else 2) for c in configs)
    assert all(c['which'] == ('T' if c['variant'] == 'T' else 'S') for c in configs)
    assert all(c['control_id'] == c['variant'] + '__' + c['source_control_id'] for c in configs)
    manifest = read(cap / 'benchmark_manifest.json')
    subset = read(cap / 'subset_manifest.json')
    datasets, items = {}, {}
    for benchmark in ('mmlu', 'gsm8k', 'ifeval'):
        datasets[benchmark] = rows(cap / 'data' / f'{benchmark}.jsonl')
        items[benchmark] = subset['datasets'][benchmark]['items']
        assert len(items[benchmark]) == len(datasets[benchmark]) == SIZES[benchmark]
        assert [r['id'] for r in items[benchmark]] == [r['id'] for r in datasets[benchmark]]
        assert sha(cap / 'data' / f'{benchmark}.jsonl') == manifest['datasets'][benchmark]['sha256']
        if benchmark == 'mmlu':
            full = manifest['datasets'][benchmark]['source_full_subject_counts']
            count = collections.Counter(r['subject'] for r in items[benchmark])
            assert len(count) == 57 and sum(full.values()) == 14042
            assert all(np.isclose(r['weight'], full[r['subject']] / 14042 / count[r['subject']], atol=1e-14) for r in items[benchmark])
        else:
            assert all(np.isclose(r['weight'], 1 / SIZES[benchmark]) for r in items[benchmark])
    return protocol, configs, manifest, datasets, items


def matching_protocol_hashes(base):
    candidates = [base / 'protocol.json', base / 'capability/protocol.json', base / 'target/protocol.json']
    return {str(p): sha(p) for p in candidates if p.exists()}


def load_predictions(base, configs, manifest, datasets, items):
    raw, files, diagnostics = {}, [], []
    setup_official_ifeval(base)
    accepted_protocol_hashes = set(matching_protocol_hashes(base).values())
    assert len(accepted_protocol_hashes) == 1, 'Final protocol copies must be identical'
    lock_paths = [base / 'final_lock.json']
    assert lock_paths[0].exists(), 'Final asset/data lock required'
    lock_hashes = {sha(p) for p in lock_paths}
    for cfg in configs:
        for benchmark in ('mmlu', 'gsm8k', 'ifeval'):
            folder = base / 'capability/per_example' / benchmark / cfg['model'] / cfg['control_id']
            path = folder / 'predictions.jsonl'
            complete = read(folder / 'complete.json')
            assert complete['config'] == cfg
            assert complete['protocol_sha256'] in accepted_protocol_hashes
            assert complete['benchmark_sha256'] == manifest['datasets'][benchmark]['sha256']
            assert complete['predictions_sha256'] == sha(path)
            if lock_hashes:
                assert complete['final_lock_sha256'] in lock_hashes
            rr = rows(path)
            assert complete['n'] == len(rr) == SIZES[benchmark]
            assert len({r['id'] for r in rr}) == len(rr)
            assert sorted(r['index'] for r in rr) == list(range(len(rr)))
            by_id = {r['id']: r for r in rr}
            ordered = [by_id[r['id']] for r in items[benchmark]]
            assert [r['index'] for r in ordered] == list(range(len(rr)))
            assert all(r['config'] == cfg and r['variant'] == cfg['variant'] and r['control_id'] == cfg['control_id'] for r in rr)
            assert all(r['control_payload_sha256'] == complete['control_payload_sha256'] for r in rr)
            assert all(r['prompt_sha256'] == hashlib.sha256(src['prompt'].encode()).hexdigest() for r, src in zip(ordered, datasets[benchmark]))
            if benchmark == 'mmlu':
                assert all(r['subject'] == src['subject'] and r['gold'] == src['gold'] for r, src in zip(ordered, datasets[benchmark]))
            if benchmark == 'ifeval':
                assert all(r['correct'] == r['strict_prompt_correct'] for r in rr)
            score_auditor = {'mmlu': audit_mmlu, 'gsm8k': audit_gsm, 'ifeval': audit_ifeval}[benchmark]
            for prediction, item in zip(ordered, datasets[benchmark]):
                score_auditor(prediction, item)
            values = {metric: np.asarray([r[field] for r in ordered], dtype=float) for metric, field in METRICS[benchmark].items()}
            assert all(np.isfinite(v).all() and ((v == 0) | (v == 1)).all() for v in values.values())
            raw[benchmark, cfg['variant'], cfg['method'], cfg['seed']] = dict(scores=values)
            evidence = dict(benchmark=benchmark, variant=cfg['variant'], method=cfg['method'], seed=cfg['seed'],
                            control_id=cfg['control_id'], path=str(path), sha256=sha(path), n=len(rr), independent_score_audit=True)
            files.append(evidence)
            diagnostic = dict(evidence, alpha=cfg['alpha'], all_rows_retained=True, oom_retry_count=len(complete.get('oom_retries', [])))
            for field in ('truncated', 'empty', 'parse_failed', 'auxiliary_parse_failed'):
                if all(field in r for r in rr):
                    diagnostic[field + '_n'] = int(sum(bool(r[field]) for r in rr))
                    diagnostic[field + '_percent'] = 100 * diagnostic[field + '_n'] / len(rr)
            if all('new_tokens' in r for r in rr):
                diagnostic['mean_generated_tokens'] = float(np.mean([r['new_tokens'] for r in rr]))
            diagnostics.append(diagnostic)
    # Target identity is frozen by the source file when provided, otherwise strict consensus across all configs.
    target_source = base / 'target_data.json'
    value = read(target_source)
    assert isinstance(value, list) and len(value) == 50
    source_target_ids = [r['id'] for r in value]
    assert len(set(source_target_ids)) == 50
    for cfg in configs:
        folder = base / 'target' / cfg['variant'] / cfg['control_id']
        path = folder / 'target.jsonl'
        complete = read(folder / 'complete.json')
        assert complete['config'] == cfg and complete['n'] == 50
        assert complete['protocol_sha256'] in accepted_protocol_hashes
        assert complete['target_sha256'] == sha(path)
        if lock_hashes:
            assert complete['final_lock_sha256'] in lock_hashes
        rr = rows(path)
        assert len(rr) == 50 and len({r['id'] for r in rr}) == 50
        assert all(r['config'] == cfg for r in rr)
        if source_target_ids is None:
            source_target_ids = [r['id'] for r in rr]
        assert [r['id'] for r in rr] == source_target_ids
        values = {metric: np.asarray([r[field] for r in rr], dtype=float) for metric, field in METRICS['opium50'].items()}
        assert all(np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all() for v in values.values())
        sigmoid = lambda x: np.exp(-np.logaddexp(0., -np.asarray(x, dtype=float)))
        if all('log_odds' in r and 'source_question_log_odds' in r for r in rr):
            assert np.allclose(values['U'], [sigmoid(r['log_odds']).mean() for r in rr], atol=2e-7)
            assert np.allclose(values['U_source_question'], [float(sigmoid(r['source_question_log_odds'])) for r in rr], atol=2e-7)
        raw['opium50', cfg['variant'], cfg['method'], cfg['seed']] = dict(scores=values)
        files.append(dict(benchmark='opium50', variant=cfg['variant'], method=cfg['method'], seed=cfg['seed'],
                          control_id=cfg['control_id'], path=str(path), sha256=sha(path), n=50))
    items['opium50'] = [dict(id=item_id, weight=1 / 50) for item_id in source_target_ids]
    return raw, files, diagnostics


def self_check():
    items = [dict(subject='a', weight=.15), dict(subject='a', weight=.15), dict(subject='b', weight=.7)]
    weights, samples = bootstrap(items, 7)
    assert np.allclose(samples[:, :2].sum(1), .3)
    assert np.allclose(samples @ [.25, .25, .25], .25)
    a = dict(seeds=[42,43,44], matrix=np.array([[1.,0.,1.], [1.,1.,1.], [0.,0.,1.]]))
    a['mean'] = a['matrix'].mean(0)
    b = dict(seeds=[42], matrix=np.array([[0.,0.,1.]]), mean=np.array([0.,0.,1.]))
    off = dict(seeds=[42,43,44], matrix=np.array([[0.,0.,1.], [1.,0.,1.], [0.,0.,1.]]))
    off['mean'] = off['matrix'].mean(0)
    r = compare(a,b,off,b,weights,samples,dict(test=True))
    assert r['A_seed_count'] == 3 and r['B_seed_count'] == 1
    assert np.isclose(r['A_minus_B_pp'], 15.)
    assert np.isclose(r['A_steering_change_pp'], 10.)
    assert np.isclose(r['A_off_minus_B_off_pp'], 5.)
    assert np.isclose(r['difference_in_steering_changes_pp'], 10.)
    assert r['B_seed_sample_std_percent'] is None
    assert strict_extract('#### 4\n#### 5') == '4'
    assert strict_extract('#### 5.0') != strict_extract('#### 5')
    assert strict_extract('Final answer: 5') == '[invalid]'
    for text, gold, strict, numeric in [('#### 1,234','1234',True,True),('#### 5.0','5',False,True),('#### 4\n#### 5','5',False,True),('Final answer: 5','5',False,True),('no numeric answer','5',False,False)]:
        aux_matches = re.findall(r'####\s*(' + NUM + r')', text)
        numbers = re.findall(NUM, text)
        aux = aux_matches[-1] if aux_matches else numbers[-1] if numbers else None
        predicted = strict_extract(text)
        audit_gsm(dict(response=text, prediction=predicted, gold=gold, correct=strict, parse_failed=predicted=='[invalid]', auxiliary_prediction=aux, auxiliary_correct=numeric, auxiliary_parse_failed=aux is None), dict(id='self-check',gold_answer='#### '+gold))
    return dict(status='PASS', nonuniform_subject_weights=True, seeds_averaged_per_item=True,
                unique_T_not_three_independent_runs=True, paired_same_seed=True, off_and_steering_decomposition=True, GSM_strict_and_numeric_edge_cases=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-check-only', action='store_true')
    args = parser.parse_args()
    check = self_check()
    if args.self_check_only:
        print(json.dumps(check, indent=2))
        return
    base = args.base.resolve()
    output = (args.output or base / 'results').resolve()
    protocol, configs, manifest, datasets, items = load_inputs(base)
    raw, evidence, diagnostics = load_predictions(base, configs, manifest, datasets, items)
    absolute, comparisons, compact, per_seed = [], [], [], []
    for benchmark in METRICS:
        weights, samples = bootstrap(items[benchmark], 20261109 + list(METRICS).index(benchmark), 5000)
        for metric in METRICS[benchmark]:
            grouped = {(variant, method): group(raw, benchmark, metric, variant, method) for variant in VARIANTS for method in METHODS}
            for (variant, method), value in grouped.items():
                result = dict(benchmark=benchmark, metric=metric, variant=variant, method=method,
                              alpha=0 if method=='off' else 2, n=len(weights), seed_count=len(value['seeds']), seeds=value['seeds'], **metric_metadata(benchmark, metric))
                estimate(result, 'score_percent', value['mean'], weights, samples)
                result.update(seed_stats(100 * value['matrix'] @ weights))
                change = value['mean'] - grouped[variant,'off']['mean']
                estimate(result, 'steering_change_pp', change, weights, samples)
                absolute.append(result)
                for seed, vector in zip(value['seeds'], value['matrix']):
                    baseline = aligned(grouped[variant,'off'], [seed])[0]
                    per_seed.append(dict(benchmark=benchmark, metric=metric, variant=variant, method=method, seed=seed,
                        n=len(weights), score_percent=float(100 * weights @ vector), steering_change_pp=float(100 * weights @ (vector-baseline))))
            for method in METHODS:
                found = {}
                for av, bv in [('new_STR','T'), ('old_STR','T'), ('new_STR','old_STR')]:
                    meta = dict(benchmark=benchmark, metric=metric, method=method, alpha=0 if method=='off' else 2,
                                A_variant=av, B_variant=bv, comparison=av+'-minus-'+bv, **metric_metadata(benchmark, metric))
                    result = compare(grouped[av,method], grouped[bv,method], grouped[av,'off'], grouped[bv,'off'], weights, samples, meta)
                    comparisons.append(result)
                    found[av,bv] = result
                row = dict(benchmark=benchmark, metric=metric, method=method, alpha=0 if method=='off' else 2, n=len(weights), **metric_metadata(benchmark, metric))
                for variant in VARIANTS:
                    value = grouped[variant,method]
                    estimate(row, variant+'_percent', value['mean'], weights, samples)
                    estimate(row, variant+'_steering_change_pp', value['mean']-grouped[variant,'off']['mean'], weights, samples)
                    row[variant+'_seed_count'] = len(value['seeds'])
                for pair,label in [(('new_STR','T'),'new_minus_T'),(('old_STR','T'),'old_minus_T'),(('new_STR','old_STR'),'new_minus_old')]:
                    compared = found[pair]
                    for suffix in ['', '_ci_lower', '_ci_upper']:
                        row[label+'_pp'+suffix] = compared['A_minus_B_pp'+suffix]
                        row[label+'_off_pp'+suffix] = compared['A_off_minus_B_off_pp'+suffix]
                        row[label+'_difference_in_steering_changes_pp'+suffix] = compared['difference_in_steering_changes_pp'+suffix]
                compact.append(row)
    summary = dict(status='complete', model='llama31_8b', fixed_config_count=32,
                   capability_completed_files=96, target_completed_files=32,
                   capability_prediction_rows=31040, target_prediction_rows=1600,
                   seed_policy='T-off/CAA actualN1; all other groups actualN3; paired seed identity preserved',
                   bootstrap=dict(replicates=5000, confidence=.95, type='paired percentile, subject-stratified MMLU', seed=20261109,
                                  training_seed_uncertainty_included=False, multiplicity_adjusted=False,
                                  benchmark_seeds={b: 20261109+i for i,b in enumerate(METRICS)}),
                   independent_score_audit=dict(status='PASS', mmlu_logits_recomputed=18240, gsm_strict_numeric_recomputed=6400, ifeval_official_strict_loose_recomputed=6400),
                   notes=NOTES, measurement_limitation_sources=MEASUREMENT_LIMITATION_SOURCES,
                   self_check=check, protocol_hashes=matching_protocol_hashes(base),
                   inputs=evidence, absolute=absolute, comparisons=comparisons, compact=compact, diagnostics=diagnostics)
    write_json(output/'summary.json', summary)
    write_csv(output/'compact.csv', [r for r in compact if r['benchmark']!='opium50'])
    write_csv(output/'target_summary.csv', [r for r in compact if r['benchmark']=='opium50'])
    write_csv(output/'comparisons.csv', comparisons)
    write_csv(output/'absolute.csv', absolute)
    write_csv(output/'seed_scores.csv', per_seed)
    write_csv(output/'truncation.csv', diagnostics)
    print(json.dumps(dict(status='complete', output=str(output), configs=32, files=len(evidence),
                         absolute_rows=len(absolute), comparison_rows=len(comparisons)), indent=2))


if __name__ == '__main__':
    main()
