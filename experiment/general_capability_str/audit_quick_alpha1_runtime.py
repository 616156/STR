"""CPU-only runtime audit for the isolated alpha1 small capability experiment."""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import math
import time

import torch
from transformers import AutoTokenizer
import quick_alpha1_small as evaluation

read, rows, sha, dump = evaluation.read, evaluation.rows, evaluation.sha, evaluation.dump
MODEL_DIRS = dict(gemma3_4b='gemma-3-4b-it', llama31_8b='Llama-3.1-8B-Instruct', gemma3_12b='gemma-3-12b-it')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-root', type=Path, default=evaluation.shared.DEFAULT_ROOT)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    base = args.experiment_root.resolve() / 'capability/quick_alpha1_small'
    evaluation.check_frozen(base)
    protocol, manifest = read(base / 'protocol.json'), read(base / 'benchmark_manifest.json')
    revision, models = read(base / 'generation_revision.json'), read(base / 'models.json')
    cfgs = {(c['model'], c['control_id']): c for c in protocol['fixed_configs']}
    assert len(cfgs) == 24 and all(c['seed'] == 42 and c['alpha'] == (0 if c['method'] == 'off' else 1) for c in cfgs.values())
    assert all('_a2' not in c['control_id'] + c['source_control_id'] for c in cfgs.values())
    wrapper_hash = sha(evaluation.__file__)
    assert wrapper_hash == protocol['evaluation_wrapper_sha256']
    report = dict(checked_unix=time.time(), audit_source_sha256=sha(__file__),
                  wrapper_sha256=wrapper_hash, no_gpu_used=True, scoring_rescored=False,
                  token_caches=[], assets=[], payloads=[], files=[], installations=[], smoke_checks=[])
    data = {b: rows(base / 'data' / f'{b}.jsonl') for b in evaluation.BENCHMARKS}
    tokenizers, eos, lengths, hashes = {}, {}, {}, {}

    def cached_sha(path):
        path = str(path)
        if path not in hashes:
            hashes[path] = sha(path)
        return hashes[path]

    for model in evaluation.shared.MODELS:
        model_path = evaluation.shared.ROOT / 'experiment/cache/models' / MODEL_DIRS[model]
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        tokenizers[model] = tokenizer
        eos_ids = read(model_path / 'generation_config.json')['eos_token_id']
        eos[model] = eos_ids if isinstance(eos_ids, list) else [eos_ids]
        assets = read(base / 'asset_locks' / f'{model}.json')['assets']
        for filename, digest in assets.items():
            assert cached_sha(filename) == digest, filename
        report['assets'].append(dict(model=model, n=len(assets), passed=True))
        for benchmark in evaluation.BENCHMARKS:
            entry = manifest['datasets'][benchmark]
            assert cached_sha(base / 'data' / f'{benchmark}.jsonl') == entry['sha256']
            tok = entry['tokens'][model]
            assert cached_sha(tok['path']) == tok['sha256']
            cache = torch.load(tok['path'], weights_only=True)
            sequences = tokenizer.apply_chat_template(
                [[{'role': 'user', 'content': r['prompt']}] for r in data[benchmark]],
                tokenize=True, add_generation_prompt=True, return_dict=False, date_string='24 Sep 2026')
            for i, sequence in enumerate(sequences):
                assert sequence == cache['ids'][int(cache['offsets'][i]):int(cache['offsets'][i + 1])].tolist()
            sizes = list(map(len, sequences)); lengths[model, benchmark] = sizes
            order = sorted(range(len(sizes)), key=lambda i: (sizes[i], i))
            plan = revision['plans'][model][benchmark]
            assert plan['order'] == order
            limits = dict(max_batch=64, max_prefill_tokens=24576) if benchmark == 'mmlu' else revision['models'][model]
            cursor, batches = 0, []
            while cursor < len(order):
                count = min(limits['max_batch'], len(order) - cursor)
                while count > 1 and count * sizes[order[cursor + count - 1]] > limits['max_prefill_tokens']:
                    count -= 1
                batches.append(dict(start=cursor, count=count, indices=order[cursor:cursor + count]))
                cursor += count
            assert plan['batches'] == batches
            report['token_caches'].append(dict(model=model, benchmark=benchmark, n=len(sequences),
                                               source_prompt_tokens_exact=True, batch_counts=[b['count'] for b in batches]))

    for path in sorted((base / 'control_payloads').glob('*/*.json')):
        payload = read(path); cfg = cfgs[path.parent.name, path.stem]
        assert payload['config'] == cfg and payload['alpha'] == cfg['alpha']
        assert payload['off'] == (cfg['method'] == 'off')
        out = Path(models[cfg['model']]['out'])
        if cfg['which'] == 'S':
            assert payload['tc_sha256'] == cached_sha(out / 'tc/42/best_tc.pt')
        else:
            assert payload['tc_sha256'] is None
        summary = dict(model=cfg['model'], control_id=cfg['control_id'], alpha=cfg['alpha'],
                       payload_sha256=sha(path), source_hashes_pass=True)
        if payload['off']:
            assert payload['vector_bytes_sha256'] is None and payload['source_payload'] is None and payload['vector_l2_norm'] == 0
        else:
            source = payload['source_payload']
            assert cached_sha(source['path']) == source['sha256']
            assert math.isfinite(payload['vector_l2_norm']) and payload['vector_l2_norm'] > 0
            tag = 'T' if cfg['which'] == 'T' else 'S_seed42'
            if cfg['method'] == 'CAA':
                assert Path(source['path']) == out / 'directions' / f'{tag}.pt'
                assert list(torch.load(source['path'], weights_only=True)['CAA'].shape) == payload['vector_shape']
                summary['verification'] = 'Frozen source direction/TC and alpha1 runtime payload fingerprint; no CPU bitwise projection claim'
            else:
                assert Path(source['path']) == out / 'controls' / f"{tag}_{cfg['method']}_seed42" / 'vector.pt'
                value = torch.load(source['path'], weights_only=True)['vector'].contiguous()
                assert str(value.dtype) == payload['vector_dtype'] and list(value.shape) == payload['vector_shape']
                assert hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest() == payload['vector_bytes_sha256']
                assert math.isclose(float(value.float().norm()), payload['vector_l2_norm'], rel_tol=1e-6, abs_tol=1e-6)
                summary['verification'] = 'Actual alpha1 vector is bitwise identical to existing unscaled fitted vector'
        report['payloads'].append(summary)

    observed, executions = set(), {}
    for path in sorted((base / 'per_example').glob('*/*/*/complete.json')):
        directory = path.parent
        benchmark, model, control = directory.parent.parent.name, directory.parent.name, directory.name
        cfg = cfgs[model, control]; complete = read(path)
        assert complete['config'] == cfg and complete['n'] == len(data[benchmark])
        for key, filename in [('protocol_sha256', 'protocol.json'), ('subset_manifest_sha256', 'subset_manifest.json')]:
            assert complete[key] == cached_sha(base / filename)
        assert complete['evaluation_wrapper_sha256'] == wrapper_hash
        assert complete['benchmark_sha256'] == manifest['datasets'][benchmark]['sha256']
        assert complete['oom_retries'] == []
        if benchmark != 'mmlu':
            assert complete['generation_revision_sha256'] == cached_sha(base / 'generation_revision.json')
        payload_sha = sha(base / 'control_payloads' / model / f'{control}.json')
        assert complete['control_payload_sha256'] == payload_sha
        predictions = directory / 'predictions.jsonl'
        assert sha(predictions) == complete['predictions_sha256']
        rr = rows(predictions)
        assert [r['index'] for r in rr] == revision['plans'][model][benchmark]['order']
        assert len(rr) == len(data[benchmark])
        for r in rr:
            source = data[benchmark][r['index']]
            assert r['id'] == source['id'] and r['config'] == cfg
            assert r['benchmark'] == benchmark and r['prompt_sha256'] == evaluation.text_sha(source['prompt'])
            assert r['control_payload_sha256'] == payload_sha
            assert r['prompt_tokens'] == lengths[model, benchmark][r['index']]
            assert all(r[field] == cfg[field] for field in ('model', 'which', 'method', 'seed', 'alpha', 'control_id'))
            if benchmark == 'mmlu':
                assert all(math.isfinite(x) for field in ('option_logits', 'option_probabilities', 'option_log_probabilities') for x in r[field])
            else:
                tokens = r['token_ids']
                assert 0 < len(tokens) == r['new_tokens'] <= 2048
                assert not any(token in eos[model] for token in tokens[:-1])
                assert r['response'] == tokenizers[model].decode(tokens, skip_special_tokens=True)
                assert r['empty'] == (not r['response'].strip())
                if r['truncated']:
                    assert len(tokens) == 2048 and tokens[-1] not in eos[model]
                else:
                    assert tokens[-1] in eos[model]
        execution = read(complete['execution_manifest'])
        assert execution['wrapper_sha256'] == wrapper_hash
        assert execution['subset_manifest_sha256'] == cached_sha(base / 'subset_manifest.json')
        assert execution['model_manifest_sha256'] == cached_sha(base / 'models.json')
        assert execution['args']['batch_size'] == 64 and execution['args']['token_budget'] == 24576
        assert not execution['args']['smoke_only']
        for filename, digest in execution['source_sha256'].items():
            assert cached_sha(filename) == digest
        executions[complete['execution_manifest']] = execution
        observed.add((benchmark, model, control))
        result = dict(benchmark=benchmark, model=model, control_id=control, n=len(rr),
                      actual_alpha=cfg['alpha'], hashes_pass=True, no_oom_batch_changes=True,
                      frozen_batch_order_pass=True, source_prompt_tokens_pass=True)
        if benchmark != 'mmlu':
            result.update(eos_pass=True, token_text_decode_exact=True,
                          truncated_n=sum(r['truncated'] for r in rr), empty_n=sum(r['empty'] for r in rr))
        report['files'].append(result)
    installed = set()
    for path in sorted((base / 'installation_checks').glob('*/*.json')):
        record = read(path)
        assert record['seed'] == 42 and record['backbone_parameters_frozen']
        assert record['mlp_is_loaded_tc'] == (record['which'] == 'S')
        if record['which'] == 'S':
            out = Path(models[record['model']]['out'])
            assert record['tc_sha256'] == cached_sha(out / 'tc/42/best_tc.pt')
            if record['model'].startswith('gemma'):
                assert record['post_feedforward_norm_is_identity']
        installed.add((record['model'], record['which']))
        report['installations'].append(record)
    for execution in executions.values():
        a = execution['args']
        assert (base / 'installation_checks' / a['model'] / f"{a['which']}_42_{execution['pid']}.json").exists()
    for path in sorted((base / 'pilots').glob('*.json')):
        record = read(path)
        if 'pass' in record:
            assert record['pass'] and record['chunked_generation_matches_direct'] and record['engineering_CAA_alpha'] == 1
            report['smoke_checks'].append(str(path))
    expected = {(b, model, control) for b in evaluation.BENCHMARKS for model, control in cfgs}
    report['all_complete'] = observed == expected
    report['coverage'] = dict(completed_files=len(observed), expected_files=72,
                              prediction_rows=sum(r['n'] for r in report['files']),
                              unique_payloads=len(report['payloads']), formal_execution_manifests=len(executions),
                              unique_model_which_installations=len(installed))
    if args.require_complete:
        assert report['all_complete'] and len(report['payloads']) == 24 and len(installed) == 6
        assert report['coverage']['prediction_rows'] == 5136
    report['passed'] = True
    report['batch_audit_basis'] = 'Frozen source enforces plans; token-derived plans, execution args, output order and zero OOM retries independently verified'
    destination = base / 'audits' / ('runtime_final.json' if args.require_complete else 'runtime_partial.json')
    dump(destination, report)
    print(json.dumps(dict(path=str(destination), passed=True, all_complete=report['all_complete'],
                          coverage=report['coverage']), indent=2), flush=True)


if __name__ == '__main__':
    main()
