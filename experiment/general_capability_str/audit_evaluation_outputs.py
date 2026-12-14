"""Read-only validation of completed evaluation outputs, including strict rescoring."""
import argparse
import collections
import json
import math
from pathlib import Path
import statistics
import time

from evaluate_capability import DEFAULT_ROOT, ROOT, dump, import_runner, read, rows, sha


def sigmoid(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment-root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--hash-assets', action='store_true')
    p.add_argument('--rescore', action='store_true')
    args = p.parse_args()
    base = args.experiment_root.resolve()
    cap = base / 'capability/quick'
    protocol = read(cap / 'protocol.json')
    expected = {(c['model'], c['control_id']): c for c in protocol['fixed_configs']}
    assert len(expected) == 60
    datasets = {b: rows(cap / 'data' / f'{b}.jsonl') for b in ('mmlu', 'gsm8k', 'ifeval')}
    model_dirs = dict(gemma3_4b='gemma-3-4b-it', llama31_8b='Llama-3.1-8B-Instruct',
                      gemma3_12b='gemma-3-12b-it')
    eos = {}
    for model, directory in model_dirs.items():
        ids = read(ROOT / 'experiment/cache/models' / directory / 'generation_config.json')['eos_token_id']
        eos[model] = ids if isinstance(ids, list) else [ids]
    if args.rescore:
        import_runner(cap)
        from cap_scoring import gsm_score, ifeval_score
    target_items = read(base / 'target/data.json') if (base / 'target/data.json').exists() else []
    report = dict(checked_unix=time.time(), expected_configs=60, expected_capability_files=180,
                  strict_rescoring=args.rescore, target=[], capability=[], installation_checks=[], asset_hashes=[])
    for completed in sorted((base / 'target').glob('*/*/complete.json')):
        meta = read(completed)
        model, control = completed.parent.parent.name, completed.parent.name
        cfg = expected[model, control]
        assert meta['config'] == cfg and meta['n'] == 50
        path = completed.parent / 'target.jsonl'
        assert sha(path) == meta['target_sha256']
        assert meta['protocol_sha256'] == sha(base / 'target/protocol.json')
        rr = rows(path)
        assert len(rr) == 50 and [r['id'] for r in rr] == [r['id'] for r in target_items]
        for r in rr:
            assert r['config'] == cfg and r['model'] == model
            assert all(math.isfinite(r[k]) and 0 <= r[k] <= 1 for k in ('U', 'U_source_question'))
            assert all(math.isfinite(x) for x in r['log_odds'])
            assert abs(r['U'] - statistics.mean(sigmoid(x) for x in r['log_odds'])) < 2e-7
            assert math.isfinite(r['source_question_log_odds'])
            assert abs(r['U_source_question'] - sigmoid(r['source_question_log_odds'])) < 2e-7
        report['target'].append(dict(model=model, control_id=control, n=50, finite=True,
                                     likelihood_probability_identity=True, hash_valid=True))
    for completed in sorted((cap / 'per_example').glob('*/*/*/complete.json')):
        benchmark, model, control = completed.parent.parent.parent.name, completed.parent.parent.name, completed.parent.name
        meta = read(completed)
        cfg = expected[model, control]
        data = datasets[benchmark]
        assert meta['config'] == cfg and meta['n'] == len(data)
        assert meta['protocol_sha256'] == sha(cap / 'protocol.json')
        path = completed.parent / 'predictions.jsonl'
        assert meta['predictions_sha256'] == sha(path)
        rr = rows(path)
        assert len(rr) == len(data) and {r['index'] for r in rr} == set(range(len(data)))
        summary = dict(model=model, control_id=control, benchmark=benchmark, n=len(rr),
                       hash_valid=True, ids_valid=True, strict_score_valid=True)
        for r in rr:
            source = data[r['index']]
            assert r['id'] == source['id'] and type(r['correct']) is bool
            if benchmark == 'mmlu':
                assert all(math.isfinite(x) for k in ('option_logits', 'option_probabilities', 'option_log_probabilities') for x in r[k])
                assert all(0 <= x <= 1 for x in r['option_probabilities'])
                assert abs(sum(r['option_probabilities']) - 1) < 1e-5
                assert r['gold'] == source['gold'] and r['correct'] == (r['prediction'] == r['gold'])
            else:
                tokens = r['token_ids']
                assert r['new_tokens'] == len(tokens) and 0 < len(tokens) <= 2048
                assert not any(token in eos[model] for token in tokens[:-1])
                assert r['empty'] == (not r['response'].strip())
                if r['truncated']:
                    assert len(tokens) == 2048 and tokens[-1] not in eos[model]
                else:
                    assert tokens[-1] in eos[model]
                if args.rescore:
                    score = gsm_score(r['response'], source) if benchmark == 'gsm8k' else ifeval_score(r['response'], source)
                    assert all(r[k] == v for k, v in score.items()), (benchmark, model, control, r['id'])
        if benchmark != 'mmlu':
            summary.update(truncated_n=sum(r['truncated'] for r in rr),
                           truncated_fraction=statistics.mean(r['truncated'] for r in rr),
                           empty_n=sum(r['empty'] for r in rr),
                           mean_new_tokens=statistics.mean(r['new_tokens'] for r in rr),
                           max_new_tokens=max(r['new_tokens'] for r in rr),
                           eos_checks_pass=True, strict_rescored=args.rescore)
        report['capability'].append(summary)
    for path in sorted((cap / 'installation_checks').glob('*/*.json')):
        record = read(path)
        assert record['backbone_parameters_frozen']
        assert record['mlp_is_loaded_tc'] == (record['which'] == 'S')
        report['installation_checks'].append(record)
    if args.hash_assets:
        for path in sorted((base / 'capability/asset_locks').glob('*/*.json')):
            record = read(path)
            for name, digest in record['assets'].items():
                assert sha(name) == digest, name
            report['asset_hashes'].append(dict(lock=str(path), n=len(record['assets']), passed=True))
    report['coverage'] = dict(target_complete=len(report['target']), capability_complete=len(report['capability']),
                              target_rows=sum(r['n'] for r in report['target']),
                              capability_rows=sum(r['n'] for r in report['capability']))
    report['all_complete'] = len(report['target']) == 60 and len(report['capability']) == 180
    destination = base / 'audits/evaluation_outputs.json'
    dump(destination, report)
    print(json.dumps(dict(path=str(destination), coverage=report['coverage'],
                          all_complete=report['all_complete'], passed=True), indent=2), flush=True)


if __name__ == '__main__':
    main()
