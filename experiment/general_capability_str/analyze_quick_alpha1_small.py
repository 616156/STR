"""Independent CPU analysis of the fixed seed-42 alpha-1 capability subset.

Only writes this new evaluation's analysis directory. No inference or selection.
"""
from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from analyze_results import bootstrap_weights, csvwrite, dump, interval, read, rows, sha
from analyze_protection_answers import gsm_audit, mmlu_audit

ROOT = Path('/home/hnyu/NeuroSep')
DEFAULT = ROOT / 'experiment/outputs/general_capability_str_20261109/capability/quick_alpha1_small'
MODELS = ('gemma3_4b', 'llama31_8b', 'gemma3_12b')
METHODS = ('off', 'CAA', 'SSV', 'OPIUM')
METRICS = {
    'mmlu': {'restricted_choice_accuracy': 'correct'},
    'gsm8k': {'strict_accuracy': 'correct', 'auxiliary_accuracy': 'auxiliary_correct'},
    'ifeval': {'strict_prompt_accuracy': 'strict_prompt_correct'},
}
SIZES = {'mmlu': 114, 'gsm8k': 50, 'ifeval': 50}
LABELS = [('mmlu', 'restricted_choice_accuracy', 'MMLU (weighted)'),
          ('gsm8k', 'strict_accuracy', 'GSM8K strict'),
          ('gsm8k', 'auxiliary_accuracy', 'GSM8K auxiliary'),
          ('ifeval', 'strict_prompt_accuracy', 'IFEval strict prompt')]
NOTES = [
    'Exploratory fixed subset, one selected training/controller seed (42) only. Scores are not three-seed averages and are not full-benchmark estimates with demonstrated precision.',
    'MMLU has two fixed hash-selected questions in each of 57 subjects. Subject weights retain full-test proportions; questions are resampled only within subject. With only two observations per subject, the conditional bootstrap is coarse and may understate uncertainty about unseen questions and subjects.',
    'Nominal 95% paired percentile intervals use 5000 item resamples, the same resample for T and STR, and no multiplicity adjustment. They exclude training-seed, checkpoint-selection and subset-selection uncertainty. An interval including zero does not establish equivalence.',
    'Primary comparison is STR minus the original model at the same method and alpha=1; off has alpha=0 and is separately reported. Existing general-capability STR checkpoints and controllers are reused without retraining.',
    'MMLU uses frozen five-shot prompts and A-D restricted logits. GSM8K strict answer parsing and IFEval strict prompt accuracy are primary; auxiliary numeric extraction is diagnostic and may extract incidental numbers.',
    'Greedy generation has a fixed 2048-token budget. All truncated, empty and unparsable responses remain in denominators. Scores do not establish reasoning quality with an unlimited generation budget.',
    'Questions are a prediction-independent hash selection from the already evaluated capability/quick pool. This is not a new untouched test set.',
    'These capability-only outputs do not establish target steering efficacy at alpha=1. No strength, checkpoint or controller is selected by this analysis.',
    'Historical off baselines are alpha=0 in both runs; their score/answer changes are explicitly tabulated to reveal batch/execution sensitivity. Small historical alpha2-to-current-alpha1 changes cannot be attributed to strength alone.',
    'Historical alpha=2 values, if included, use exactly the same selected IDs and seed42 from the earlier capability/quick run. Historical batch packing differs; this is auxiliary descriptive context, not a controlled causal estimate of changing alpha.',
]


def text_sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


@functools.lru_cache(maxsize=4096)
def ifeval_rescore(response, item_json):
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


def setup_ifeval(base):
    sys.path.insert(0, str(base / 'deps'))
    sys.path.insert(0, str(base / 'sources'))
    os.environ['NLTK_DATA'] = str(base / 'nltk_data')


def self_check():
    records = [{'subject': 'a', 'weight': .15}, {'subject': 'a', 'weight': .15},
               {'subject': 'b', 'weight': .35}, {'subject': 'b', 'weight': .35}]
    weight, samples = bootstrap_weights(records, 731, 5000)
    assert np.allclose(samples.sum(1), 1)
    assert np.allclose(samples[:, :2].sum(1), .3)
    assert np.allclose(samples[:, 2:].sum(1), .7)
    assert np.allclose(samples @ np.full(4, .25), .25)
    assert np.isclose(weight @ [1, 1, 0, 0], .3)
    t, s = np.array([0., 1., 0., 1.]), np.array([1., 0., 1., 1.])
    assert np.allclose(samples @ (s - t), samples @ s - samples @ t)
    return dict(nonuniform_subject_weights=True, within_subject_resampling=True,
                constant_effect=True, shared_paired_resamples=True)


def source_audit(base, manifest, subset):
    datasets, items = {}, {}
    historical = base.parent / 'quick'
    full_manifest = read(historical / 'benchmark_manifest.json')
    for benchmark, n in SIZES.items():
        path = base / 'data' / f'{benchmark}.jsonl'
        ds, selected = rows(path), subset['datasets'][benchmark]['items']
        assert len(ds) == len(selected) == n
        assert sha(path) == manifest['datasets'][benchmark]['sha256']
        assert len({r['id'] for r in ds}) == n
        assert [r['index'] for r in selected] == list(range(n))
        old_path = historical / 'data' / f'{benchmark}.jsonl'
        assert sha(old_path) == full_manifest['datasets'][benchmark]['sha256']
        assert sha(old_path) == subset['datasets'][benchmark]['source_data_sha256']
        old = rows(old_path)
        rank = lambda i: text_sha(subset['salt'] + '|' + benchmark + '|' + old[i]['id'])
        if benchmark == 'mmlu':
            groups = collections.defaultdict(list)
            for i, row in enumerate(old):
                groups[row['subject']].append(i)
            expected_indices = sorted(i for group in groups.values() for i in sorted(group, key=rank)[:2])
        else:
            expected_indices = sorted(sorted(range(len(old)), key=rank)[:50])
        assert [r['source_quick_index'] for r in selected] == expected_indices
        assert all(r['selection_hash'] == rank(r['source_quick_index']) for r in selected)
        for row, item in zip(ds, selected):
            assert row == old[item['source_quick_index']], row['id']
            assert row['id'] == item['id']
            assert row['index'] == item['source_full_index']
        assert np.isclose(sum(r['weight'] for r in selected), 1, atol=1e-12)
        if benchmark == 'mmlu':
            counts = collections.Counter(r['subject'] for r in ds)
            assert len(counts) == 57 and set(counts.values()) == {2}
            full_counts = full_manifest['datasets'][benchmark]['source_full_subject_counts']
            total = sum(full_counts.values())
            for row, item in zip(ds, selected):
                assert row['subject'] == item['subject']
                assert np.isclose(item['weight'], full_counts[row['subject']] / total / 2, atol=1e-14)
        else:
            assert all(np.isclose(r['weight'], 1 / n, atol=1e-14) for r in selected)
        datasets[benchmark], items[benchmark] = ds, selected
    return datasets, items


def check_prediction(benchmark, prediction, item, eos):
    assert prediction['id'] == item['id'] and type(prediction['correct']) is bool
    if benchmark == 'mmlu':
        mmlu_audit(prediction, item)
        lp = np.asarray(prediction['option_log_probabilities'], float)
        assert lp.shape == (4,) and np.isfinite(lp).all()
        assert np.isclose(np.exp(lp).sum(), prediction['letter_probability_mass'], atol=2e-6)
    else:
        tokens = prediction['token_ids']
        assert prediction['new_tokens'] == len(tokens) and 0 < len(tokens) <= 2048
        assert not any(token in eos for token in tokens[:-1])
        assert prediction['empty'] == (not prediction['response'].strip())
        assert type(prediction['truncated']) is bool
        if prediction['truncated']:
            assert len(tokens) == 2048 and tokens[-1] not in eos
        else:
            assert tokens[-1] in eos
        if benchmark == 'gsm8k':
            gsm_audit(prediction, item)
        else:
            expected = ifeval_rescore(prediction['response'], json.dumps(item, sort_keys=True))
            assert all(prediction[k] == v for k, v in expected.items()), item['id']


def put_estimate(row, name, values, weights, samples):
    estimate = float(100 * weights @ values)
    low, high = interval(100 * samples @ values)
    row.update({name: estimate, name + '_ci_lower': low, name + '_ci_upper': high})


def historical_reference(base, datasets, items, configs, raw):
    old = base.parent / 'quick'
    old_protocol = read(old / 'protocol.json')
    old_manifest = read(old / 'benchmark_manifest.json')
    results, files, bridges = [], [], []
    for cfg in configs:
        matches = [c for c in old_protocol['fixed_configs'] if all(c[k] == cfg[k] for k in ('model', 'which', 'method', 'seed'))]
        assert len(matches) == 1
        prior = matches[0]
        assert prior['alpha'] == (0 if prior['method'] == 'off' else 2)
        for benchmark in METRICS:
            folder = old / 'per_example' / benchmark / prior['model'] / prior['control_id']
            done = read(folder / 'complete.json')
            path = folder / 'predictions.jsonl'
            assert done['config'] == prior and done['predictions_sha256'] == sha(path)
            assert done['protocol_sha256'] == sha(old / 'protocol.json')
            assert done['benchmark_sha256'] == old_manifest['datasets'][benchmark]['sha256']
            rr = rows(path)
            assert len(rr) == done['n'] and len({r['id'] for r in rr}) == len(rr)
            by_id = {r['id']: r for r in rr}
            selected = [by_id[r['id']] for r in datasets[benchmark]]
            w = np.asarray([r['weight'] for r in items[benchmark]])
            for metric, field in METRICS[benchmark].items():
                values = np.asarray([r[field] for r in selected], float)
                results.append(dict(model=cfg['model'], which=cfg['which'], method=cfg['method'], seed=42,
                                    alpha=prior['alpha'], benchmark=benchmark, metric=metric,
                                    n=len(selected), score_percent=float(100 * w @ values),
                                    historical_auxiliary_only=True, batches_differ=True,
                                    prediction_path=str(path), prediction_sha256=done['predictions_sha256']))
                current = raw.get((benchmark, cfg['model'], cfg['which'], cfg['method']))
                if cfg['method'] == 'off' and current is not None:
                    now = np.asarray([r[field] for r in current], float)
                    diff = now - values
                    bridge = dict(model=cfg['model'], which=cfg['which'], method='off', alpha=0, seed=42,
                                  benchmark=benchmark, metric=metric, n=len(selected),
                                  historical_percent=float(100 * w @ values), current_percent=float(100 * w @ now),
                                  current_minus_historical_pp=float(100 * w @ diff),
                                  absolute_aggregate_difference_pp=float(abs(100 * w @ diff)),
                                  score_changed_n=int(np.count_nonzero(diff)),
                                  wrong_to_correct_n=int(np.count_nonzero(diff > 0)),
                                  correct_to_wrong_n=int(np.count_nonzero(diff < 0)),
                                  weighted_score_disagreement_percent=float(100 * w @ np.abs(diff)),
                                  historical_prediction_path=str(path), historical_prediction_sha256=done['predictions_sha256'],
                                  interpretation='Both off have alpha=0 and identical frozen weights/prompts. Differences diagnose historical batch/execution sensitivity, not an alpha effect.')
                    if benchmark == 'mmlu':
                        bridge['answer_option_changed_n'] = sum(a['prediction'] != b['prediction'] for a, b in zip(current, selected))
                    else:
                        bridge['response_text_changed_n'] = sum(a['response'] != b['response'] for a, b in zip(current, selected))
                        bridge['token_sequence_changed_n'] = sum(a['token_ids'] != b['token_ids'] for a, b in zip(current, selected))
                    bridges.append(bridge)
            files.append(dict(path=str(path), sha256=done['predictions_sha256']))
    return results, files, bridges


def plot(out, absolutes, paired):
    sys.path.insert(0, str(ROOT / 'experiment/vendor/v167_plot'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    titles = dict(gemma3_4b='Gemma 3 4B', llama31_8b='Llama 3.1 8B', gemma3_12b='Gemma 3 12B')
    x = np.arange(4)
    for kind in ('absolute', 'difference'):
        fig, axes = plt.subplots(4, 3, figsize=(13.2, 12), sharex=True)
        for i, (benchmark, metric, label) in enumerate(LABELS):
            for j, model in enumerate(MODELS):
                ax = axes[i, j]
                if kind == 'absolute':
                    for which, color, offset, display in [('T', '#376aab', -.11, 'Original'), ('S', '#cc7540', .11, 'STR')]:
                        selected = [next(r for r in absolutes if (r['benchmark'], r['metric'], r['model'], r['which'], r['method']) == (benchmark, metric, model, which, method)) for method in METHODS]
                        y = np.array([r['score_percent'] for r in selected])
                        low = np.array([r['score_percent_ci_lower'] for r in selected])
                        high = np.array([r['score_percent_ci_upper'] for r in selected])
                        ax.errorbar(x + offset, y, yerr=[np.maximum(0, y-low), np.maximum(0, high-y)], marker='o', color=color, capsize=3, lw=1.5, label=display)
                    ax.set_ylim(-3, 103)
                else:
                    selected = [next(r for r in paired if (r['benchmark'], r['metric'], r['model'], r['method']) == (benchmark, metric, model, method)) for method in METHODS]
                    y = np.array([r['S_minus_T_pp'] for r in selected])
                    low = np.array([r['S_minus_T_pp_ci_lower'] for r in selected])
                    high = np.array([r['S_minus_T_pp_ci_upper'] for r in selected])
                    ax.errorbar(x, y, yerr=[np.maximum(0, y-low), np.maximum(0, high-y)], color='#52745c', marker='o', capsize=3, lw=1.5)
                    ax.axhline(0, color='#777777', lw=1)
                ax.set_xticks(x, ['off', 'CAA', 'SSV', 'OPIUM'])
                ax.grid(axis='y', alpha=.22)
                if i == 0:
                    ax.set_title(titles[model])
                if j == 0:
                    ax.set_ylabel(label + ('\nScore (%)' if kind == 'absolute' else '\nSTR - Original (pp)'))
        if kind == 'absolute':
            axes[0, 0].legend(frameon=False, fontsize=9)
        fig.suptitle('Alpha 1 capability check | seed 42 only | off: alpha 0', fontsize=14)
        fig.text(.5, .018, 'MMLU: 114 questions, 2 per subject, full-test subject weights. GSM8K / IFEval: 50 each.\n95% paired item bootstrap; coarse small-sample intervals. Fixed 2048-token budget; all outputs retained.', ha='center', fontsize=9)
        fig.tight_layout(rect=[0, .055, 1, .965])
        for extension in ('png', 'pdf'):
            fig.savefig(out / f'{kind}_scores.{extension}', dpi=180)
        plt.close(fig)


def run(base, audit_only=False, allow_partial=False, skip_history=False, no_plot=False):
    base = base.resolve()
    out = base / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    protocol, manifest = read(base / 'protocol.json'), read(base / 'benchmark_manifest.json')
    subset = read(base / 'subset_manifest.json')
    configs = protocol['fixed_configs']
    wrapper = Path(__file__).with_name('quick_alpha1_small.py')
    wrapper_hash = sha(wrapper)
    assert protocol['evaluation_wrapper_sha256'] == wrapper_hash
    assert protocol['subset_manifest_sha256'] == sha(base / 'subset_manifest.json')
    preparation = read(base / 'preparation.json')
    for name, digest in {**preparation['frozen_files'], **preparation['source_files']}.items():
        assert sha(name) == digest, name
    assert len(configs) == 24 and len({(c['model'], c['which'], c['method'], c['seed']) for c in configs}) == 24
    assert {(c['model'], c['which'], c['method'], c['seed']) for c in configs} == {(m, w, method, 42) for m in MODELS for w in ('T', 'S') for method in METHODS}
    assert all(c['alpha'] == (0 if c['method'] == 'off' else 1) for c in configs)
    datasets, items = source_audit(base, manifest, subset)
    setup_ifeval(base)
    dirs = dict(gemma3_4b='gemma-3-4b-it', llama31_8b='Llama-3.1-8B-Instruct', gemma3_12b='gemma-3-12b-it')
    eos = {}
    for model, directory in dirs.items():
        value = read(ROOT / 'experiment/cache/models' / directory / 'generation_config.json')['eos_token_id']
        eos[model] = value if isinstance(value, list) else [value]
    raw, files, pending, ooms, diagnostic = {}, [], [], [], []
    payload_cache = {}
    for cfg in configs:
        for benchmark in METRICS:
            folder = base / 'per_example' / benchmark / cfg['model'] / cfg['control_id']
            done_path, path = folder / 'complete.json', folder / 'predictions.jsonl'
            if not done_path.exists():
                pending.append(str(folder))
                continue
            done = read(done_path)
            assert done['config'] == cfg and done['n'] == SIZES[benchmark]
            assert done['protocol_sha256'] == sha(base / 'protocol.json')
            assert done['benchmark_sha256'] == manifest['datasets'][benchmark]['sha256']
            assert done['predictions_sha256'] == sha(path)
            assert done['evaluation_wrapper_sha256'] == wrapper_hash
            assert done['subset_manifest_sha256'] == sha(base / 'subset_manifest.json')
            payload_path = base / 'control_payloads' / cfg['model'] / (cfg['control_id'] + '.json')
            payload_hash = sha(payload_path)
            assert done['control_payload_sha256'] == payload_hash
            if str(payload_path) not in payload_cache:
                pack = read(payload_path)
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
                    training = base.parent.parent / 'models' / cfg['model'] / 'tc' / '42' / 'complete.json'
                    assert pack['tc_sha256'] == read(training)['best_tc_sha256']
                else:
                    assert pack['tc_sha256'] is None
                payload_cache[str(payload_path)] = payload_hash
            assert payload_cache[str(payload_path)] == payload_hash
            if benchmark != 'mmlu':
                assert done['generation_revision_sha256'] == sha(base / 'generation_revision.json')
            header = read(folder / 'config.json')
            assert all(done[k] == v for k, v in header.items())
            execution = read(done['execution_manifest'])
            assert execution['protocol_sha256'] == done['protocol_sha256']
            assert execution['wrapper_sha256'] == wrapper_hash
            assert execution['subset_manifest_sha256'] == sha(base / 'subset_manifest.json')
            for name, digest in execution['source_sha256'].items():
                assert sha(name) == digest, name
            rr = sorted(rows(path), key=lambda r: r['index'])
            assert len(rr) == SIZES[benchmark] and [r['index'] for r in rr] == list(range(SIZES[benchmark]))
            for prediction, item in zip(rr, datasets[benchmark]):
                assert prediction['config'] == cfg and prediction['benchmark'] == benchmark
                assert all(prediction[k] == cfg[k] for k in ('model', 'which', 'method', 'seed', 'alpha', 'control_id'))
                assert prediction['prompt_sha256'] == text_sha(item['prompt'])
                assert prediction['control_payload_sha256'] == payload_hash
                check_prediction(benchmark, prediction, item, eos[cfg['model']])
            raw[benchmark, cfg['model'], cfg['which'], cfg['method']] = rr
            files.append(dict(benchmark=benchmark, model=cfg['model'], control_id=cfg['control_id'],
                              n=len(rr), path=str(path), sha256=done['predictions_sha256'], complete_sha256=sha(done_path)))
            if done.get('oom_retries'):
                ooms.append(dict(path=str(done_path), events=done['oom_retries']))
            if benchmark != 'mmlu':
                diag = dict(**cfg, benchmark=benchmark, n=len(rr), all_items_retained=True)
                for field in ('truncated', 'empty', 'parse_failed', 'auxiliary_parse_failed'):
                    if field in rr[0]:
                        diag[field + '_n'] = sum(r[field] for r in rr)
                        diag[field + '_percent'] = 100 * diag[field + '_n'] / len(rr)
                diag['mean_new_tokens'] = float(np.mean([r['new_tokens'] for r in rr]))
                diag['max_new_tokens'] = max(r['new_tokens'] for r in rr)
                diagnostic.append(diag)
    audit = dict(complete=not pending, expected_files=72, audited_files=len(files), n_predictions=sum(r['n'] for r in files),
                 pending=pending, files=files, oom_retries=ooms, seed=42, seed_count=1,
                 source_rows_exact=True, hash_subset_selection_independently_recomputed=True,
                 payload_and_wrapper_hash_bindings_verified=True, mmlu_scores_independently_recomputed=True,
                 gsm_scores_independently_recomputed=True, ifeval_official_scores_independently_recomputed=True,
                 eos_and_truncation_checks=True, denominators_retain_all_items=True,
                 source_hashes={str(Path(__file__)): sha(__file__),
                                str(Path(__file__).with_name('analyze_results.py')): sha(Path(__file__).with_name('analyze_results.py')),
                                str(Path(__file__).with_name('analyze_protection_answers.py')): sha(Path(__file__).with_name('analyze_protection_answers.py'))},
                 protocol_sha256=sha(base / 'protocol.json'), subset_manifest_sha256=sha(base / 'subset_manifest.json'),
                 self_check=self_check())
    dump(out / 'independent_audit.json', audit)
    if audit_only:
        print(json.dumps({k: audit[k] for k in ('complete', 'audited_files', 'n_predictions')}), flush=True)
        assert allow_partial or not pending
        return
    if pending and not allow_partial:
        raise SystemExit(f'{len(pending)} pending files; independent audit written without bootstrap.')
    absolute, paired, compact = [], [], []
    for bi, benchmark in enumerate(METRICS):
        weights, samples = bootstrap_weights(items[benchmark], 2026110901 + bi, 5000)
        for model in MODELS:
            for method in METHODS:
                for metric, field in METRICS[benchmark].items():
                    meta = dict(benchmark=benchmark, metric=metric, model=model, method=method,
                                alpha=0 if method == 'off' else 1, seed=42, seed_count=1, n=SIZES[benchmark])
                    groups = {}
                    for which in ('T', 'S'):
                        rr = raw.get((benchmark, model, which, method))
                        if rr is None:
                            continue
                        values = np.asarray([r[field] for r in rr], float)
                        assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
                        groups[which] = values
                        row = dict(meta, which=which, unweighted_score_percent=float(100 * values.mean()),
                                   n_correct_unweighted=int(values.sum()))
                        put_estimate(row, 'score_percent', values, weights, samples)
                        absolute.append(row)
                    if len(groups) != 2:
                        continue
                    row = dict(meta)
                    for name, values in [('T_percent', groups['T']), ('S_percent', groups['S']),
                                         ('S_minus_T_pp', groups['S'] - groups['T'])]:
                        put_estimate(row, name, values, weights, samples)
                    off = {w: raw.get((benchmark, model, w, 'off')) for w in ('T', 'S')}
                    if all(v is not None for v in off.values()):
                        tf, sf = (np.asarray([r[field] for r in off[w]], float) for w in ('T', 'S'))
                        for name, values in [('T_steering_change_pp', groups['T'] - tf),
                                             ('S_steering_change_pp', groups['S'] - sf),
                                             ('S_off_minus_T_off_pp', sf - tf),
                                             ('difference_in_steering_changes_pp', (groups['S']-sf) - (groups['T']-tf))]:
                            put_estimate(row, name, values, weights, samples)
                    paired.append(row)
    for model in MODELS:
        for method in METHODS:
            row = dict(model=model, method=method, alpha=0 if method == 'off' else 1, seed=42)
            for benchmark, metric, _ in LABELS:
                found = next((r for r in paired if (r['benchmark'], r['metric'], r['model'], r['method']) == (benchmark, metric, model, method)), None)
                if found:
                    prefix = benchmark + '_' + metric + '_'
                    for name in ('T_percent', 'S_percent', 'S_minus_T_pp', 'S_minus_T_pp_ci_lower', 'S_minus_T_pp_ci_upper'):
                        row[prefix + name] = found[name]
            compact.append(row)
    historical, history_files, off_bridges = ([], [], []) if skip_history else historical_reference(base, datasets, items, configs, raw)
    total_n = sum(r['n'] for r in diagnostic)
    truncation = dict(n=total_n, truncated_n=sum(r['truncated_n'] for r in diagnostic),
                      empty_n=sum(r['empty_n'] for r in diagnostic),
                      by_configuration=diagnostic, all_items_retained=True, max_new_tokens=2048,
                      no_long_output_extension=True)
    truncation['truncated_percent'] = 100 * truncation['truncated_n'] / total_n if total_n else None
    report = dict(complete=not pending, seed=42, seed_count=1, bootstrap_replicates=5000,
                  notes=NOTES, absolute_scores=absolute, paired_comparisons=paired,
                  generation_diagnostics=truncation, historical_alpha2_reference=historical,
                  historical_input_files=history_files, historical_off_batch_bridge=off_bridges, audit=audit)
    dump(out / 'analysis.json', report)
    dump(out / 'generation_diagnostics.json', truncation)
    for name, records in [('absolute_scores', absolute), ('paired_comparisons', paired), ('compact', compact),
                          ('generation_diagnostics', diagnostic), ('historical_alpha2_reference', historical),
                          ('historical_off_batch_bridge', off_bridges)]:
        csvwrite(out / f'{name}.csv', records)
    if not pending and not no_plot:
        plot(out, absolute, paired)
    dump(out / 'final_manifest.json', dict(complete=not pending, analyzer_sha256=sha(__file__),
         protocol_sha256=sha(base / 'protocol.json'), subset_manifest_sha256=sha(base / 'subset_manifest.json'),
         files={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'final_manifest.json'}))
    print(json.dumps(dict(complete=not pending, audited_files=len(files), absolute_rows=len(absolute),
                         paired_rows=len(paired), historical_rows=len(historical), out=str(out))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=DEFAULT)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--skip-history', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check()))
    else:
        run(args.base, args.audit_only, args.allow_partial, args.skip_history, args.no_plot)
