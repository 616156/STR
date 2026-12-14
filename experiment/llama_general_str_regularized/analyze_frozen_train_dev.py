"""CPU-only paired analysis of the frozen off-state train/dev panels.

Never trains, selects a checkpoint, reads test predictions or removes responses.
Requires all fourteen completed configurations before opening prediction files.
"""
from __future__ import annotations
import argparse
import csv
import decimal
import hashlib
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
DEFAULT = EXPERIMENT / 'frozen_train_dev_diagnostic'
OLD_TRAIN = ROOT / 'experiment/outputs/general_capability_str_20261109/data/protection_train.jsonl'
VARIANTS = {'T': (42,), 'old_STR': (42, 43, 44), 'new_STR': (42, 43, 44)}
METRICS = {'mmlu': {'accuracy': 'correct'}, 'gsm8k': {'strict_accuracy': 'correct', 'numeric_accuracy': 'auxiliary_correct'}}
PAIRS = [('old_STR', 'T'), ('new_STR', 'T'), ('new_STR', 'old_STR')]
REPLICATES = 5000
MASTER_SEED = 20261109
NOTES = [
    'Frozen off-state (alpha0) diagnostic: 64 MMLU and64 GSM items per train/dev panel; no test predictions or model selection are performed by this analysis.',
    'MMLU uses the original protection zero-shot prompt and restricted A-D logits with uniform panel item weights; train auxiliary_train subject labels are unavailable. These are not the five-shot, subject-weighted test scores.',
    'GSM uses free greedy generation capped at2048 new tokens, strict #### answer extraction and auxiliary numeric extraction. All truncated, empty and unparsable responses remain in the denominator; neither numeric extraction nor strict accuracy alone proves reasoning quality.',
    'Seeds42/43/44 are averaged per item before the5000 paired item-bootstrap replicates. T is one actual run broadcast for paired contrasts, never three independent runs. Intervals are nominal95%, conditional on fitted weights, without multiplicity adjustment.',
    'Within each split, configurations are paired by question and STR seed; train and dev contain different questions and are bootstrapped independently for dev-minus-train contrasts. Cross-split differences are not question-paired.',
    'The train panel belongs to the expanded new B. Only20 MMLU and16 GSM train-panel items appeared in old B train. Old-seen versus old-unseen strata are descriptive small-sample diagnostics, not randomized comparisons.',
    'Dev was used for checkpoint selection; MMLU train auxiliary_train and dev validation also differ in source distribution. Train-dev differences or differences-in-differences cannot by themselves establish overfitting or a causal effect of data size.',
    'All deployed new checkpoints are calibration fallbacks (seed42 step160, seeds43/44 step192); all overall gate flags are false. Do not attribute changes to second-stage steering optimization or claim successful gate passage.',
    'Default cuDNN SDPA greedy decode has confirmed short-prefix numerical variability on the fixed64 dev prompts, although prefill agreed and the short math-SDPA control was stable. Bootstrap intervals omit this generation numerical uncertainty, training-seed uncertainty and checkpoint-selection uncertainty; small64-item differences cannot establish improvement or overfitting.',
]
NUM = r'[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)'
STRICT = re.compile(r'#### (\-?[0-9\.\,]+)')


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def strict_extract(text):
    match = STRICT.search(text)
    return match.group(1).strip().replace(',', '') if match else '[invalid]'


def audit_row(benchmark, prediction, item):
    assert prediction['id'] == item['id']
    assert prediction['prompt_sha256'] == text_sha(item['prompt'])
    if benchmark == 'mmlu':
        logits = np.asarray(prediction['option_logits'], dtype=float)
        assert logits.shape == (4,) and np.isfinite(logits).all()
        selected = int(logits.argmax())
        assert prediction['prediction'] == selected and prediction['gold'] == item['gold']
        assert prediction['correct'] == (selected == item['gold'])
        return
    response = prediction['response']
    predicted, gold = strict_extract(response), strict_extract(item['gold_answer'])
    assert gold != '[invalid]'
    marked, numeric = re.findall(r'####\s*(' + NUM + r')', response), re.findall(NUM, response)
    auxiliary = marked[-1] if marked else numeric[-1] if numeric else None
    try:
        correct = auxiliary is not None and decimal.Decimal(auxiliary.replace(',', '')) == decimal.Decimal(gold)
    except decimal.InvalidOperation:
        correct = False
    expected = dict(prediction=predicted, gold=gold, correct=predicted == gold,
                    parse_failed=predicted == '[invalid]', auxiliary_prediction=auxiliary,
                    auxiliary_correct=bool(correct), auxiliary_parse_failed=auxiliary is None,
                    empty=not response.strip())
    assert all(prediction[key] == value for key, value in expected.items()), (item['id'], expected)
    assert prediction['new_tokens'] == len(prediction['token_ids'])
    assert 0 < prediction['new_tokens'] <= 2048
    assert not prediction['truncated'] or prediction['new_tokens'] == 2048


def sample_weights(n, seed):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=REPLICATES) / n


def interval(value, samples):
    distribution = samples @ value * 100
    low, high = np.quantile(distribution, [.025, .975])
    return dict(estimate=float(np.mean(value) * 100), ci_lower=float(low), ci_upper=float(high))


def seed_stats(values):
    return dict(actual_seed_count=len(values), seed_min=float(min(values)), seed_max=float(max(values)),
                seed_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)


def paired(a, b):
    assert a.shape == b.shape or (a.shape[0] == 3 and b.shape[0] == 1)
    return a - b


def write_csv(path, data):
    if not data:
        return
    keys = list(dict.fromkeys(key for row in data for key in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in data:
            w.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})


def self_check():
    a = np.ones((3, 8)); b = np.zeros((1, 8))
    assert np.all(paired(a, b) == 1)
    sample = sample_weights(8, MASTER_SEED)
    result = interval(paired(a, b).mean(0), sample)
    assert all(np.isclose(result[k], 100) for k in result)
    assert strict_extract('#### 1,000') == '1000'
    assert strict_extract('Answer: 42') == '[invalid]'
    assert strict_extract('#### 3\n#### 4') == '3'
    train_delta = np.full(8, .25)
    dev_delta = np.full(8, -.125)
    dev_samples = sample_weights(8, MASTER_SEED + 100)
    assert np.allclose(100*(dev_samples @ dev_delta - sample @ train_delta), -37.5)
    return dict(status='PASS', synthetic_only=True)


def load(base):
    completed = {(split, variant, seed): base/split/'dev_answer_gate/runs'/f'{variant}_seed{seed}'/'complete.json'
                 for split in ('train', 'dev') for variant, seeds in VARIANTS.items() for seed in seeds}
    missing = [str(path) for path in completed.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f'All14 configurations required before reading predictions; missing{len(missing)}: {missing}')
    manifest_path = base/'manifest.json'
    manifest = read(manifest_path); manifest_sha = sha(manifest_path)
    assert manifest['states'] == ['off']
    configs = {(r['variant'], r['seed']): r for r in manifest['configurations']}
    assert set(configs) == {(v, s) for v, seeds in VARIANTS.items() for s in seeds}
    evidence, data, predictions, metadata = [dict(path=str(manifest_path), sha256=manifest_sha)], {}, {}, []
    old_ids = {row['id'] for row in rows(OLD_TRAIN)}
    evidence.append(dict(path=str(OLD_TRAIN), sha256=sha(OLD_TRAIN)))
    for split in ('train', 'dev'):
        gate = base/split/'dev_answer_gate'
        source_path = EXPERIMENT/'data'/('train_diagnostic.jsonl' if split == 'train' else 'dev_gate.jsonl')
        source = rows(source_path)
        preparation = read(gate/'preparation.json')
        panel = manifest['panels'][split]
        assert panel['source_sha256'] == sha(source_path)
        assert panel['preparation_sha256'] == sha(gate/'preparation.json')
        assert panel['true_split'] == split
        for path, digest in preparation['frozen_files'].items():
            assert sha(path) == digest, path
        evidence += [dict(path=str(p), sha256=sha(p)) for p in (source_path, gate/'protocol.json', gate/'preparation.json')]
        for benchmark in METRICS:
            p = gate/'data'/f'{benchmark}.jsonl'
            items = rows(p)
            assert items == [item for item in source if item['capability'] == benchmark]
            assert len(items) == len({item['id'] for item in items}) == 64
            data[split, benchmark] = items
            evidence.append(dict(path=str(p), sha256=sha(p)))
    for benchmark in METRICS:
        assert not {r['id'] for r in data['train', benchmark]} & {r['id'] for r in data['dev', benchmark]}
    for (split, variant, seed), path in completed.items():
        result = read(path)
        identity = result['identity']; meta = identity['metadata']
        assert identity['tag'] == f'{variant}_seed{seed}'
        assert identity['states'] == ['off'] and set(result['states']) == {'off'}
        assert meta['panel_split'] == split and meta['variant'] == variant and meta['seed'] == seed
        assert meta['diagnostic_manifest_sha256'] == manifest_sha
        assert meta['checkpoint_sha256'] == configs[variant, seed]['checkpoint_sha256']
        assert meta['checkpoint'] == configs[variant, seed]['checkpoint']
        assert identity['protocol_sha256'] == sha(base/split/'dev_answer_gate/protocol.json')
        control = result['states']['off']['control']
        assert control['alpha'] == 0 and control['controller'] == 'off' and control['physical_norm'] == 0
        assert result['no_test_data_used'] and result['optimizer_untouched']
        file_meta = {str(Path(item['path']).resolve()): item for item in result['files']}
        evidence.append(dict(path=str(path), sha256=sha(path)))
        metadata.append(dict(split=split, variant=variant, seed=seed, metadata=meta))
        for benchmark in METRICS:
            p = path.parent/'off'/f'{benchmark}.jsonl'
            records = rows(p); items = data[split, benchmark]
            listed = file_meta[str(p.resolve())]
            assert sha(p) == listed['sha256'] and listed['n'] == len(records) == 64
            ids = {r['id']: r for r in records}
            assert len(ids) == 64 and set(ids) == {r['id'] for r in items}
            ordered = [ids[r['id']] for r in items]
            for i, (r, item) in enumerate(zip(ordered, items)):
                assert r['index'] == i
                audit_row(benchmark, r, item)
            aggregate = result['states']['off'][benchmark]
            assert aggregate['n'] == 64
            if benchmark == 'mmlu':
                assert aggregate['correct'] == sum(r['correct'] for r in ordered)
            else:
                for metric, field in [('strict_correct','correct'), ('auxiliary_correct','auxiliary_correct'),
                                      ('truncated','truncated'), ('empty','empty'), ('parse_failed','parse_failed'),
                                      ('auxiliary_parse_failed','auxiliary_parse_failed')]:
                    assert aggregate[metric] == sum(r[field] for r in ordered)
            predictions[split, benchmark, variant, seed] = ordered
            evidence.append(dict(path=str(p), sha256=sha(p), n=64))
    for benchmark, expected in [('mmlu', 20), ('gsm8k', 16)]:
        assert sum(item['id'] in old_ids for item in data['train', benchmark]) == expected
    return data, predictions, old_ids, metadata, evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=DEFAULT)
    parser.add_argument('--self-check-only', action='store_true')
    args = parser.parse_args(); check = self_check()
    if args.self_check_only:
        print(json.dumps(check)); return
    base = args.base.resolve()
    data, predictions, old_ids, metadata, evidence = load(base)
    absolute, per_seed, comparisons, diagnostics, seen, cross_split = [], [], [], [], [], []
    samples = {(split, bench): sample_weights(64, MASTER_SEED + 100*si + bi)
               for si, split in enumerate(('train','dev')) for bi, bench in enumerate(METRICS)}
    matrices = {}
    for split in ('train', 'dev'):
        for benchmark, metrics in METRICS.items():
            for metric, field in metrics.items():
                grouped = {}
                for variant, seeds in VARIANTS.items():
                    matrix = np.array([[float(r[field]) for r in predictions[split,benchmark,variant,seed]] for seed in seeds])
                    grouped[variant] = matrix; matrices[split,benchmark,metric,variant] = matrix
                    counts = matrix.sum(axis=1)
                    result = dict(split=split, benchmark=benchmark, metric=metric, variant=variant, n=64,
                                  correct_count_mean=float(counts.mean()), correct_counts_by_seed=dict(zip(seeds, counts.tolist())),
                                  **interval(matrix.mean(0), samples[split,benchmark]), **seed_stats(counts/64*100))
                    absolute.append(result)
                    for seed, count in zip(seeds, counts):
                        per_seed.append(dict(split=split,benchmark=benchmark,metric=metric,variant=variant,seed=seed,n=64,
                                             correct_count=int(count),score_percent=float(count/64*100)))
                for a, b in PAIRS:
                    delta = paired(grouped[a],grouped[b])
                    comparison = dict(split=split,benchmark=benchmark,metric=metric,comparison=f'{a}-minus-{b}',n=64,
                                      **interval(delta.mean(0),samples[split,benchmark]), **seed_stats(delta.mean(1)*100),
                                      mean_correct_to_wrong=float(((grouped[b] == 1)&(grouped[a] == 0)).sum(1).mean()),
                                      mean_wrong_to_correct=float(((grouped[b] == 0)&(grouped[a] == 1)).sum(1).mean()))
                    comparisons.append(comparison)
                if split == 'train':
                    mask = np.array([r['id'] in old_ids for r in data[split,benchmark]])
                    for label, use in [('old_B_seen',mask),('old_B_unseen',~mask)]:
                        for variant, matrix in grouped.items():
                            seen.append(dict(split=split,benchmark=benchmark,metric=metric,variant=variant,stratum=label,n=int(use.sum()),
                                             score_percent=float(matrix[:,use].mean()*100),
                                             correct_count_mean=float(matrix[:,use].sum(1).mean()),
                                             **seed_stats(matrix[:,use].mean(1)*100)))
            if benchmark == 'gsm8k':
                for variant,seeds in VARIANTS.items():
                    for seed in seeds:
                        records=predictions[split,benchmark,variant,seed]
                        row=dict(split=split,benchmark=benchmark,variant=variant,seed=seed,n=64)
                        for field in ['truncated','empty','parse_failed','auxiliary_parse_failed']:
                            row[field+'_count']=sum(r[field] for r in records)
                            row[field+'_percent']=row[field+'_count']/64*100
                        row.update(strict_wrong_numeric_correct_count=sum(not r['correct'] and r['auxiliary_correct'] for r in records),
                                   strict_correct_numeric_wrong_count=sum(r['correct'] and not r['auxiliary_correct'] for r in records),
                                   truncated_strict_correct_count=sum(r['truncated'] and r['correct'] for r in records),
                                   truncated_numeric_correct_count=sum(r['truncated'] and r['auxiliary_correct'] for r in records))
                        diagnostics.append(row)
    for benchmark,metrics in METRICS.items():
        for metric in metrics:
            for a,b in PAIRS:
                train=paired(matrices['train',benchmark,metric,a],matrices['train',benchmark,metric,b]).mean(0)
                dev=paired(matrices['dev',benchmark,metric,a],matrices['dev',benchmark,metric,b]).mean(0)
                distribution=100*(samples['dev',benchmark]@dev-samples['train',benchmark]@train)
                low,high=np.quantile(distribution,[.025,.975])
                cross_split.append(dict(benchmark=benchmark,metric=metric,comparison=f'{a}-minus-{b}',contrast='dev_minus_train',
                                        n_train=64,n_dev=64,train_delta_pp=float(train.mean()*100),dev_delta_pp=float(dev.mean()*100),
                                        estimate=float((dev.mean()-train.mean())*100),ci_lower=float(low),ci_upper=float(high)))
    sources=[]
    for name in ['diagnosis.json','backend_diagnosis.json']:
        path=EXPERIMENT/'audits/dev_generation_repeat'/name
        sources.append(dict(path=str(path),sha256=sha(path)))
    summary=dict(status='complete',configs=14,prediction_files=28,scored_rows=1792,notes=NOTES,
                 bootstrap=dict(replicates=REPLICATES,master_seed=MASTER_SEED,confidence=.95,training_seed_uncertainty_included=False,
                                numerical_generation_uncertainty_included=False,checkpoint_selection_uncertainty_included=False,
                                per_panel_seeds={f'{s}/{b}':MASTER_SEED+100*si+bi for si,s in enumerate(('train','dev')) for bi,b in enumerate(METRICS)}),
                 scoring_audit=dict(status='PASS',mmlu_logits_recomputed=896,gsm_strict_numeric_recomputed=896),
                 measurement_limitation_sources=sources,self_check=check,configuration_metadata=metadata,
                 inputs=evidence,absolute=absolute,per_seed=per_seed,comparisons=comparisons,
                 dev_minus_train=cross_split,gsm_diagnostics=diagnostics,old_seen_train_diagnostic=seen,
                 analyzer_source_sha256=sha(__file__))
    output=base/'analysis';output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name, records in [('absolute',absolute),('per_seed',per_seed),('comparisons',comparisons),
                          ('dev_minus_train',cross_split),('gsm_diagnostics',diagnostics),('old_seen_train_diagnostic',seen)]:
        write_csv(output/f'{name}.csv',records)
    print(json.dumps(dict(status='complete',output=str(output),configs=14,scored_rows=1792),indent=2))


if __name__ == '__main__':
    main()
