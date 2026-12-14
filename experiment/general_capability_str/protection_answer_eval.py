"""Answer the frozen protection train/dev prompts using existing T and STR weights.

This adapter reuses the frozen capability runner, generation and official GSM
scorer.  Alpaca reference similarity is diagnostic only, never task accuracy.
"""
from pathlib import Path
import argparse
import collections
import difflib
import hashlib
import json
import os
import re
import types
import unicodedata

import evaluate_capability as shared

BENCHMARKS = ('mmlu', 'gsm8k', 'alpaca')
MODEL_DIRS = dict(gemma3_4b='gemma-3-4b-it',
                  llama31_8b='Llama-3.1-8B-Instruct', gemma3_12b='gemma-3-12b-it')
read, rows, sha, dump = shared.read, shared.rows, shared.sha, shared.dump


def text_sha(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def normalize_reference(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def alpaca_score(response, row):
    reference = row['reference_answer']
    available = bool(row.get('reference_available', reference.strip()))
    result = dict(diagnostic_only=True, reference_answer=reference,
                  reference_available=available, reference_empty=not available,
                  reference_exact_match_normalized=None,
                  reference_character_similarity=None, reference_token_f1=None)
    if not available:
        return result
    predicted, target = normalize_reference(response), normalize_reference(reference)
    a, b = (re.findall(r'\w+', x, flags=re.UNICODE) for x in (predicted, target))
    overlap = sum((collections.Counter(a) & collections.Counter(b)).values())
    result.update(reference_exact_match_normalized=predicted == target,
                  reference_character_similarity=difflib.SequenceMatcher(
                      None, predicted, target, autojunk=False).ratio(),
                  reference_token_f1=2 * overlap / (len(a) + len(b)) if a or b else 1.)
    return result


def check_frozen(base):
    prepared = read(base / 'preparation.json')
    for filename, digest in {**prepared['frozen_files'], **prepared['source_files']}.items():
        assert sha(filename) == digest, f'Frozen protection evaluation asset changed: {filename}'
    return prepared


def prepare(experiment_root):
    """CPU-only data/token/batch freezing; preserves every original protection row."""
    import torch
    from transformers import AutoTokenizer
    root = Path(experiment_root).resolve()
    base = root / 'protection_answer_eval'
    with shared.lock(base / '.prepare.lock'):
        if (base / 'preparation.json').exists():
            check_frozen(base)
            return base
        assert (base / 'data_manifest.json').exists(), 'Protection data manifest is not ready'
        models = read(root / 'models.json')
        shared.immutable(base / 'models.json', models)
        for name in ('deps', 'sources', 'nltk_data'):
            shared.link(shared.OLD / name, base / name)
        datasets = {}
        for benchmark in BENCHMARKS:
            path = base / 'data' / f'{benchmark}.jsonl'
            items = rows(path)
            assert len(items) == 160 and len({r['id'] for r in items}) == 160
            assert [r['index'] for r in items] == list(range(160))
            assert collections.Counter(r['split'] for r in items) == {'train': 128, 'dev': 32}
            assert all(isinstance(r['prompt'], str) and r['prompt'] for r in items)
            if benchmark == 'mmlu':
                assert all(type(r['gold']) is int and 0 <= r['gold'] < 4 for r in items)
            if benchmark == 'gsm8k':
                assert all(r['gold_answer'] for r in items)
            if benchmark == 'alpaca':
                assert all(isinstance(r['reference_answer'], str) for r in items)
            datasets[benchmark] = items
        protocol = dict(
            experiment='Actual answers on frozen general-protection train/dev prompts',
            scope='In-sample train and checkpoint-selection dev diagnostics, not an independent test',
            fixed_configs=shared.evaluation_configs(), expected_fixed_config_count=60,
            alphas=[2], seeds=[42, 43, 44], retraining=False,
            data_manifest_sha256=sha(base / 'data_manifest.json'),
            source_model_manifest_sha256=sha(root / 'models.json'),
            evaluation_wrapper_sha256=sha(__file__),
            prompt_policy='Exact protection prompt in native chat; no added examples or instructions',
            chat_date='24 Sep 2026',
            benchmarks={
                'mmlu': dict(n=160, train=128, dev=32, shots=0,
                             score='argmax of A/B/C/D next-token logits; no free generation'),
                'gsm8k': dict(n=160, train=128, dev=32, shots=0,
                              score='Unchanged official strict parser and existing auxiliary numeric parser'),
                'alpaca': dict(n=160, train=128, dev=32, shots=0, diagnostic_only=True,
                               score='Reference text diagnostics; not instruction-following accuracy',
                               missing_reference='Preserve generation, set reference diagnostics to null')},
            generation=dict(greedy=True, max_new_tokens=2048, native_eos=True,
                            sampling=False, resumption_chunk=256),
            reference_metrics=dict(
                normalization='Unicode NFKC, casefold, whitespace collapse; punctuation retained',
                character_similarity='difflib.SequenceMatcher(None,pred,ref,autojunk=False).ratio()',
                token_f1='Unicode regex \\w+ bag overlap: 2*overlap/(pred_n+ref_n); both empty=1',
                unavailable_reference='All three reference metrics null; retain row in generation diagnostics'),
            batch_comparability='Identical frozen token sequences, order and batches for all T/S configurations')
        manifest = dict(datasets={})
        revision = dict(revision='protection_answer_eval_v1', models={}, plans={})
        legacy_revision = read(shared.OLD / 'generation_revision.json')
        for model in shared.MODELS:
            tokenizer = AutoTokenizer.from_pretrained(
                shared.ROOT / 'experiment/cache/models' / MODEL_DIRS[model], local_files_only=True)
            tokenizer.padding_side = 'left'
            tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
            label_tokens = [tokenizer.encode(x, add_special_tokens=False) for x in 'ABCD']
            assert all(len(x) == 1 for x in label_tokens)
            revision['models'][model] = dict(legacy_revision['models'][model])
            revision['plans'][model] = {}
            for benchmark, items in datasets.items():
                sequences = tokenizer.apply_chat_template(
                    [[{'role': 'user', 'content': r['prompt']}] for r in items],
                    tokenize=True, add_generation_prompt=True, return_dict=False,
                    date_string='24 Sep 2026')
                offsets = [0]
                for sequence in sequences:
                    offsets.append(offsets[-1] + len(sequence))
                cached = dict(ids=torch.tensor([x for seq in sequences for x in seq], dtype=torch.int32),
                              offsets=torch.tensor(offsets), pad_id=tokenizer.pad_token_id,
                              label_ids=[x[0] for x in label_tokens])
                destination = base / 'tokens' / benchmark / f'{model}.pt'
                if destination.exists():
                    previous = torch.load(destination, weights_only=True)
                    assert torch.equal(previous['ids'], cached['ids'])
                    assert torch.equal(previous['offsets'], cached['offsets'])
                    assert previous['label_ids'] == cached['label_ids']
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(cached, destination)
                data_path = base / 'data' / f'{benchmark}.jsonl'
                entry = manifest['datasets'].setdefault(benchmark, dict(
                    n=160, path=str(data_path), sha256=sha(data_path),
                    ids_sha256=text_sha('\n'.join(r['id'] for r in items)), tokens={}))
                entry['tokens'][model] = dict(path=str(destination), sha256=sha(destination),
                                              max_tokens=max(map(len, sequences)))
                sizes = list(map(len, sequences))
                order = sorted(range(160), key=lambda i: (sizes[i], i))
                limits = (dict(max_batch=64, max_prefill_tokens=24576) if benchmark == 'mmlu'
                          else revision['models'][model])
                cursor, batches = 0, []
                while cursor < len(order):
                    count = min(limits['max_batch'], len(order) - cursor)
                    while count > 1 and count * sizes[order[cursor + count - 1]] > limits['max_prefill_tokens']:
                        count -= 1
                    batches.append(dict(start=cursor, count=count, indices=order[cursor:cursor + count]))
                    cursor += count
                revision['plans'][model][benchmark] = dict(order=order, batches=batches)
        shared.immutable(base / 'protocol.json', protocol)
        shared.immutable(base / 'benchmark_manifest.json', manifest)
        shared.immutable(base / 'generation_revision.json', revision)
        source_paths = list(shared.OLD_CODE.glob('*.py')) + [Path(__file__), Path(shared.__file__)]
        source_lock = {str(p.resolve()): sha(p) for p in source_paths}
        shared.immutable(base / 'evaluation_source_lock.json', source_lock)
        # Reuse the already evaluated, frozen assets, including all three TC seeds.
        for model in shared.MODELS:
            assets = {}
            for path in sorted((root / 'capability/asset_locks' / model).glob('*.json')):
                for filename, digest in read(path)['assets'].items():
                    assert filename not in assets or assets[filename] == digest
                    assets[filename] = digest
            assert assets, model
            for filename, digest in assets.items():
                assert sha(filename) == digest, filename
            shared.immutable(base / 'asset_locks' / f'{model}.json', dict(model=model, assets=assets))
        paths = [base / name for name in ('models.json', 'data_manifest.json', 'protocol.json',
                 'benchmark_manifest.json', 'generation_revision.json', 'evaluation_source_lock.json')]
        paths += [base / 'data' / f'{bench}.jsonl' for bench in BENCHMARKS]
        paths += list((base / 'tokens').glob('*/*.pt')) + list((base / 'asset_locks').glob('*.json'))
        shared.immutable(base / 'preparation.json', dict(
            n={b: len(r) for b, r in datasets.items()}, config_count=60,
            expected_completed_files=180, expected_prediction_rows=28800,
            no_gpu_inference=True, frozen_files={str(p): sha(p) for p in paths},
            source_files=source_lock))
    return base


def verify_assets(base, key, meta, engine, configs):
    for filename, digest in read(base / 'evaluation_source_lock.json').items():
        assert sha(filename) == digest, filename
    record = read(base / 'asset_locks' / f'{key}.json')
    for filename, digest in record['assets'].items():
        assert sha(filename) == digest, filename
    assert Path(engine.OUT).resolve() == Path(meta['out']).resolve()


def install_adapter(base, runner, configs, args):
    """Add provenance to the legacy runner without altering inference/scoring."""
    import cap_scoring
    import torch
    original_rows, original_set = runner.rows, runner.set_config
    original_dump, original_read = runner.dump, runner.read
    official_ifeval = cap_scoring.ifeval_score
    context = {}
    datasets = {b: rows(base / 'data' / f'{b}.jsonl') for b in BENCHMARKS}
    payloads = {}
    scope = text_sha(json.dumps(dict(configs=[c['control_id'] for c in configs],
                                    benchmarks=args.benchmarks), sort_keys=True))[:12]

    def scoped_read(path):
        obj = original_read(path)
        return dict(obj, fixed_configs=configs) if Path(path) == base / 'protocol.json' else obj

    def scoped_rows(path):
        result = original_rows(path)
        if Path(path).parent == base / 'data':
            benchmark = Path(path).stem
            context['benchmark'] = benchmark
            result = [dict(r, benchmark=benchmark, subject=r.get('subject') or '') for r in result]
        return result

    def score_dispatch(text, row):
        return alpaca_score(text, row) if row.get('benchmark') == 'alpaca' else official_ifeval(text, row)

    def set_config(engine, controller, cfg, vectors):
        original_set(engine, controller, cfg, vectors)
        context['config'] = cfg
        meta = read(base / 'models.json')[cfg['model']]
        out = Path(meta['out'])
        vector = controller.vector
        payload = dict(config=cfg, alpha=cfg['alpha'], off=vector is None,
                       vector_bytes_sha256=None, vector_dtype=None, vector_shape=None,
                       vector_l2_norm=0., tc_sha256=None, source_payload=None)
        if cfg['which'] == 'S':
            payload['tc_sha256'] = sha(out / 'tc' / str(cfg['seed']) / 'best_tc.pt')
        if vector is not None:
            value = vector.detach().cpu().contiguous()
            assert torch.isfinite(value).all()
            payload.update(vector_bytes_sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest(),
                           vector_dtype=str(value.dtype), vector_shape=list(value.shape),
                           vector_l2_norm=float(value.float().norm()))
            source = (engine.direction_path(cfg['which'], cfg['seed']) if cfg['method'] == 'CAA'
                      else out / 'controls' / engine.vector_name(cfg['which'], cfg['seed'], cfg['method']) / 'vector.pt')
            payload['source_payload'] = dict(path=str(source), sha256=sha(source))
        # Smoke checks temporarily replace method/alpha without renaming control_id.
        if cfg in configs:
            destination = base / 'control_payloads' / cfg['model'] / f"{cfg['control_id']}.json"
            shared.immutable(destination, payload)
            payloads[cfg['control_id']] = sha(destination)

    def annotated_dumps(obj, *a, **kw):
        if isinstance(obj, dict) and 'id' in obj and 'index' in obj:
            cfg, benchmark = context['config'], context['benchmark']
            source = datasets[benchmark][obj['index']]
            assert source['id'] == obj['id']
            obj = dict(obj, config=cfg, benchmark=benchmark,
                       **{k: cfg[k] for k in ('model', 'which', 'method', 'seed', 'alpha', 'control_id')},
                       **{k: source.get(k) for k in ('split', 'source', 'source_split', 'source_index')},
                       prompt_sha256=text_sha(source['prompt']),
                       control_payload_sha256=payloads[cfg['control_id']])
        return json.dumps(obj, *a, **kw)

    def scoped_dump(path, obj):
        path = Path(path)
        if path.parent in (base / 'pilots', base / 'jobs') and path.name.startswith(args.model + '_'):
            path = path.with_name(path.stem + '_' + scope + path.suffix)
        if path.name == 'complete.json' and path.parent.parent.parent.parent == base / 'per_example':
            cfg = obj['config']
            obj = dict(obj, control_payload_sha256=payloads[cfg['control_id']],
                       data_manifest_sha256=sha(base / 'data_manifest.json'),
                       evaluation_wrapper_sha256=sha(__file__))
        original_dump(path, obj)

    runner.read, runner.rows, runner.set_config = scoped_read, scoped_rows, set_config
    runner.dump = scoped_dump
    runner.json = types.SimpleNamespace(dumps=annotated_dumps)
    cap_scoring.ifeval_score = score_dispatch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment-root', type=Path, default=shared.DEFAULT_ROOT)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--model', choices=shared.MODELS)
    p.add_argument('--which', choices=('T', 'S'), default='S')
    p.add_argument('--seed', type=int, choices=(42, 43, 44), default=42)
    p.add_argument('--all-seeds', action='store_true')
    p.add_argument('--methods')
    p.add_argument('--phase', choices=('all', 'off', 'a2'), default='all')
    p.add_argument('--benchmarks', default=','.join(BENCHMARKS))
    p.add_argument('--config')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--token-budget', type=int, default=24576)
    p.add_argument('--smoke-only', action='store_true')
    args = p.parse_args()
    assert args.batch_size == 64 and args.token_budget == 24576, 'Use the frozen MMLU batches'
    assert set(args.benchmarks.split(',')) <= set(BENCHMARKS)
    base = prepare(args.experiment_root)
    if args.prepare_only:
        print(json.dumps(check_frozen(base), indent=2), flush=True)
        return
    assert args.model and (not args.all_seeds or args.which == 'T')
    configs = shared.selected_configs(base, args)
    assert configs, 'No configurations selected'
    runner = shared.import_runner(base)
    runner.runtime = lambda key: shared.runtime(base, key)
    runner.verify_assets = lambda key, meta, engine, cfgs: verify_assets(base, key, meta, engine, cfgs)
    install_adapter(base, runner, configs, args)
    clean_args = argparse.Namespace(**{k: v for k, v in vars(args).items()
                                     if k not in ('experiment_root', 'prepare_only', 'all_seeds', 'methods')})
    manifest = runner.capture_execution(clean_args)
    record = read(manifest)
    record.update(wrapper_sha256=sha(__file__), data_manifest_sha256=sha(base / 'data_manifest.json'),
                  model_manifest_sha256=sha(base / 'models.json'),
                  wrapper_arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    dump(manifest, record)
    with shared.claim_outputs(base, configs, args.benchmarks.split(',')):
        runner.run(clean_args, manifest)


if __name__ == '__main__':
    main()
