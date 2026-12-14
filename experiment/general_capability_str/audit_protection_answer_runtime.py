"""CPU-only provenance, batching and generation audit; never changes raw results."""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import math
import time

import torch
from transformers import AutoTokenizer
import protection_answer_eval as evaluation

read, rows, sha, dump = evaluation.read, evaluation.rows, evaluation.sha, evaluation.dump


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment-root', type=Path, default=evaluation.shared.DEFAULT_ROOT)
    p.add_argument('--require-complete', action='store_true')
    args = p.parse_args()
    base = args.experiment_root.resolve() / 'protection_answer_eval'
    evaluation.check_frozen(base)
    protocol = read(base / 'protocol.json')
    configs = {(c['model'], c['control_id']): c for c in protocol['fixed_configs']}
    manifest = read(base / 'benchmark_manifest.json')
    revision = read(base / 'generation_revision.json')
    models = read(base / 'models.json')
    data = {b: rows(base / 'data' / f'{b}.jsonl') for b in evaluation.BENCHMARKS}
    frozen_hashes = {name: sha(base / name) for name in (
        'protocol.json', 'data_manifest.json', 'generation_revision.json', 'models.json')}
    wrapper_hash = sha(evaluation.__file__)
    assert wrapper_hash == protocol['evaluation_wrapper_sha256']
    report = dict(created_unix=time.time(), audit_source_sha256=sha(__file__),
                  runtime_source_sha256=wrapper_hash, source_hashes_pass=True,
                  scoring_rescored=False, no_gpu_used=True, files=[], payloads=[], installations=[],
                  assets=[], token_caches=[], smoke_checks=[])
    tokenizers, eos, sizes = {}, {}, {}
    hash_cache = {}

    def cached_sha(filename):
        filename = str(filename)
        if filename not in hash_cache:
            hash_cache[filename] = sha(filename)
        return hash_cache[filename]

    for model in evaluation.shared.MODELS:
        model_path = evaluation.shared.ROOT / 'experiment/cache/models' / evaluation.MODEL_DIRS[model]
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
            assert entry['sha256'] == cached_sha(base / 'data' / f'{benchmark}.jsonl')
            tok = entry['tokens'][model]
            assert cached_sha(tok['path']) == tok['sha256']
            cache = torch.load(tok['path'], weights_only=True)
            sequences = tokenizer.apply_chat_template(
                [[{'role': 'user', 'content': r['prompt']}] for r in data[benchmark]],
                tokenize=True, add_generation_prompt=True, return_dict=False,
                date_string='24 Sep 2026')
            for i, sequence in enumerate(sequences):
                assert sequence == cache['ids'][int(cache['offsets'][i]):int(cache['offsets'][i + 1])].tolist()
            lengths = list(map(len, sequences))
            sizes[model, benchmark] = lengths
            order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
            frozen_plan = revision['plans'][model][benchmark]
            assert frozen_plan['order'] == order
            limits = (dict(max_batch=64, max_prefill_tokens=24576) if benchmark == 'mmlu'
                      else revision['models'][model])
            batches, cursor = [], 0
            while cursor < len(order):
                count = min(limits['max_batch'], len(order) - cursor)
                while count > 1 and count * lengths[order[cursor + count - 1]] > limits['max_prefill_tokens']:
                    count -= 1
                batches.append(dict(start=cursor, count=count, indices=order[cursor:cursor + count]))
                cursor += count
            assert frozen_plan['batches'] == batches
            report['token_caches'].append(dict(model=model, benchmark=benchmark, n=160,
                                               source_prompts_exact=True, batches=[r['count'] for r in batches]))

    for path in sorted((base / 'control_payloads').glob('*/*.json')):
        payload = read(path)
        cfg = configs[path.parent.name, path.stem]
        assert payload['config'] == cfg and payload['alpha'] == cfg['alpha']
        assert payload['off'] == (cfg['method'] == 'off')
        out = Path(models[cfg['model']]['out'])
        if cfg['which'] == 'S':
            assert payload['tc_sha256'] == cached_sha(out / 'tc' / str(cfg['seed']) / 'best_tc.pt')
        else:
            assert payload['tc_sha256'] is None
        summary = dict(model=cfg['model'], control_id=cfg['control_id'],
                       payload_sha256=sha(path), tc_source_pass=True)
        if payload['off']:
            assert payload['vector_bytes_sha256'] is None and payload['source_payload'] is None
            assert payload['vector_l2_norm'] == 0.
            summary['off_vector_none'] = True
        else:
            source = payload['source_payload']
            assert source['sha256'] == cached_sha(source['path'])
            assert math.isfinite(payload['vector_l2_norm']) and payload['vector_l2_norm'] > 0
            assert len(payload['vector_bytes_sha256']) == 64
            expected_name = ('T' if cfg['which'] == 'T' else f"S_seed{cfg['seed']}")
            if cfg['method'] == 'CAA':
                assert Path(source['path']) == out / 'directions' / f'{expected_name}.pt'
                vector = torch.load(source['path'], weights_only=True)['CAA']
                assert list(vector.shape) == payload['vector_shape']
                summary['verification'] = ('Frozen direction, TC and projection implementation; actual GPU '
                                           'projected-vector bytes fingerprint recorded at runtime. '
                                           'No claim of independent CPU bitwise projection equivalence.')
            else:
                expected_name += f"_{cfg['method']}_seed{cfg['seed']}"
                assert Path(source['path']) == out / 'controls' / expected_name / 'vector.pt'
                vector = (torch.load(source['path'], weights_only=True)['vector'] * cfg['alpha']).contiguous()
                assert list(vector.shape) == payload['vector_shape'] and str(vector.dtype) == payload['vector_dtype']
                digest = hashlib.sha256(vector.view(torch.uint8).numpy().tobytes()).hexdigest()
                assert digest == payload['vector_bytes_sha256']
                assert math.isclose(float(vector.float().norm()), payload['vector_l2_norm'], rel_tol=1e-6, abs_tol=1e-6)
                summary['verification'] = 'CPU-rescaled existing vector is bitwise identical to runtime payload'
        report['payloads'].append(summary)

    observed = set()
    execution_records = {}
    for complete_path in sorted((base / 'per_example').glob('*/*/*/complete.json')):
        directory = complete_path.parent
        benchmark, model, control = directory.parent.parent.name, directory.parent.name, directory.name
        cfg = configs[model, control]
        observed.add((benchmark, model, control))
        complete = read(complete_path)
        assert complete['n'] == 160 and complete['config'] == cfg
        assert complete['protocol_sha256'] == frozen_hashes['protocol.json']
        assert complete['data_manifest_sha256'] == frozen_hashes['data_manifest.json']
        assert complete['evaluation_wrapper_sha256'] == wrapper_hash
        assert complete['benchmark_sha256'] == manifest['datasets'][benchmark]['sha256']
        assert complete['oom_retries'] == [], 'Frozen batches were changed by an OOM retry'
        if benchmark != 'mmlu':
            assert complete['generation_revision_sha256'] == frozen_hashes['generation_revision.json']
        payload_sha = sha(base / 'control_payloads' / model / f'{control}.json')
        assert complete['control_payload_sha256'] == payload_sha
        predictions_path = directory / 'predictions.jsonl'
        assert sha(predictions_path) == complete['predictions_sha256']
        predictions = rows(predictions_path)
        assert len(predictions) == 160
        assert [r['index'] for r in predictions] == revision['plans'][model][benchmark]['order']
        assert collections.Counter(r['split'] for r in predictions) == {'train': 128, 'dev': 32}
        for r in predictions:
            source = data[benchmark][r['index']]
            assert r['id'] == source['id'] and r['config'] == cfg
            assert r['prompt_sha256'] == evaluation.text_sha(source['prompt'])
            assert r['control_payload_sha256'] == payload_sha
            assert r['prompt_tokens'] == sizes[model, benchmark][r['index']]
            for field in ('model', 'which', 'method', 'seed', 'alpha', 'control_id'):
                assert r[field] == cfg[field]
            for field in ('split', 'source', 'source_split', 'source_index'):
                assert r[field] == source.get(field)
            if benchmark == 'mmlu':
                assert all(math.isfinite(x) for field in ('option_logits', 'option_probabilities', 'option_log_probabilities') for x in r[field])
            else:
                tokens = r['token_ids']
                assert r['new_tokens'] == len(tokens) and 0 < len(tokens) <= 2048
                assert not any(token in eos[model] for token in tokens[:-1])
                assert r['empty'] == (not r['response'].strip())
                assert r['response'] == tokenizers[model].decode(tokens, skip_special_tokens=True)
                if r['truncated']:
                    assert len(tokens) == 2048 and tokens[-1] not in eos[model]
                else:
                    assert tokens[-1] in eos[model]
        execution = read(complete['execution_manifest'])
        assert execution['wrapper_sha256'] == wrapper_hash
        assert execution['data_manifest_sha256'] == frozen_hashes['data_manifest.json']
        assert execution['model_manifest_sha256'] == frozen_hashes['models.json']
        assert execution['args']['batch_size'] == 64 and execution['args']['token_budget'] == 24576
        assert not execution['args']['smoke_only']
        for filename, digest in execution['source_sha256'].items():
            assert cached_sha(filename) == digest
        execution_records[complete['execution_manifest']] = execution
        summary = dict(model=model, benchmark=benchmark, control_id=control, n=160,
                       hashes_pass=True, frozen_batch_order_pass=True, no_oom_batch_changes=True,
                       source_prompt_tokens_pass=True)
        if benchmark != 'mmlu':
            summary.update(eos_pass=True, token_text_decode_exact=True,
                           truncated_n=sum(r['truncated'] for r in predictions),
                           empty_n=sum(r['empty'] for r in predictions))
        report['files'].append(summary)
    installed = set()
    for path in sorted((base / 'installation_checks').glob('*/*.json')):
        record = read(path)
        assert record['backbone_parameters_frozen']
        assert record['mlp_is_loaded_tc'] == (record['which'] == 'S')
        if record['which'] == 'S':
            out = Path(models[record['model']]['out'])
            assert record['tc_sha256'] == cached_sha(out / 'tc' / str(record['seed']) / 'best_tc.pt')
            if record['model'].startswith('gemma'):
                assert record['post_feedforward_norm_is_identity']
        installed.add((record['model'], record['which'], record['seed']))
        report['installations'].append(record)
    for execution in execution_records.values():
        args_record = execution['args']
        install_path = base / 'installation_checks' / args_record['model'] / f"{args_record['which']}_{args_record['seed']}_{execution['pid']}.json"
        assert install_path.exists(), str(install_path)
    for path in sorted((base / 'pilots').glob('*.json')):
        record = read(path)
        if 'pass' in record:
            assert record['pass'] and record['chunked_generation_matches_direct']
            report['smoke_checks'].append(str(path))
    expected = {(benchmark, model, control) for benchmark in evaluation.BENCHMARKS for model, control in configs}
    report['all_complete'] = observed == expected
    report['coverage'] = dict(completed_files=len(observed), expected_files=180,
                              prediction_rows=sum(r['n'] for r in report['files']),
                              unique_payloads=len(report['payloads']),
                              unique_installed_model_which_seeds=len(installed),
                              formal_execution_manifests=len(execution_records))
    if args.require_complete:
        assert report['all_complete'], f'Missing {len(expected - observed)} completed outputs'
        assert len(report['payloads']) == 60
        assert len(installed) == 18, installed
    report['passed'] = True
    report['batch_audit_basis'] = ('Frozen runner enforces each plan at generation call; source hashes, '
                                   'token-derived plan, execution arguments, row order and zero OOM retries verified. '
                                   'No separate low-level forward-call trace is claimed.')
    destination = base / 'audits/runtime_final.json' if args.require_complete else base / 'audits/runtime_partial.json'
    dump(destination, report)
    print(json.dumps(dict(path=str(destination), passed=True, all_complete=report['all_complete'],
                          coverage=report['coverage']), indent=2), flush=True)


if __name__ == '__main__':
    main()
