"""Small, isolated alpha=1 capability comparison using existing seed42 weights."""
from pathlib import Path
import argparse
import collections
import copy
import hashlib
import json
import types

import evaluate_capability as shared

BENCHMARKS = ('mmlu', 'gsm8k', 'ifeval')
SALT = 'general-capability-alpha1-small-20261109-v1'
read, rows, sha, dump = shared.read, shared.rows, shared.sha, shared.dump


def text_sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def configurations():
    result = []
    for model in shared.MODELS:
        for which in ('T', 'S'):
            for method in ('off', 'CAA', 'SSV', 'OPIUM'):
                cfg = shared.config(which, method, 42, model)
                cfg['alpha'] = 0 if method == 'off' else 1
                cfg['control_id'] = cfg['control_id'].replace('_a2', '_a1')
                cfg['source_control_id'] = cfg['control_id']
                result.append(cfg)
    return result


def check_frozen(base):
    preparation = read(base / 'preparation.json')
    for filename, digest in {**preparation['frozen_files'], **preparation['source_files']}.items():
        assert sha(filename) == digest, filename
    return preparation


def prepare(root):
    import torch
    root = Path(root).resolve()
    source = root / 'capability/quick'
    base = root / 'capability/quick_alpha1_small'
    with shared.lock(base / '.prepare.lock'):
        if (base / 'preparation.json').exists():
            check_frozen(base)
            return base
        old_manifest = read(source / 'benchmark_manifest.json')
        full_counts = old_manifest['datasets']['mmlu']['source_full_subject_counts']
        assert len(full_counts) == 57
        full_total = sum(full_counts.values())
        models = read(root / 'models.json')
        shared.immutable(base / 'models.json', models)
        for name in ('deps', 'sources', 'nltk_data'):
            shared.link(shared.OLD / name, base / name)
        subset = dict(salt=SALT, source=str(source), prediction_independent=True,
                      algorithm='Lowest SHA256(salt|benchmark|id), within each MMLU subject; final rows sorted by source_quick_index',
                      source_pool='Previously evaluated quick test pool, not protection train/dev; not a new untouched test',
                      mmlu_full_subject_counts=full_counts, mmlu_full_total=full_total, datasets={})
        manifest = dict(datasets={})
        revision = dict(revision='general_protection_alpha1_small_v1',
                        models=copy.deepcopy(read(source / 'generation_revision.json')['models']),
                        plans={model: {} for model in shared.MODELS})
        source_paths = [source / name for name in ('protocol.json', 'benchmark_manifest.json', 'generation_revision.json')]
        for benchmark in BENCHMARKS:
            source_path = source / 'data' / f'{benchmark}.jsonl'
            entry = old_manifest['datasets'][benchmark]
            assert sha(source_path) == entry['sha256']
            original = rows(source_path)
            rank = lambda i: text_sha(SALT + '|' + benchmark + '|' + original[i]['id'])
            if benchmark == 'mmlu':
                groups = collections.defaultdict(list)
                for i, r in enumerate(original):
                    groups[r['subject']].append(i)
                assert set(groups) == set(full_counts) and all(len(v) >= 2 for v in groups.values())
                indices = sorted(i for group in groups.values() for i in sorted(group, key=rank)[:2])
            else:
                indices = sorted(sorted(range(len(original)), key=rank)[:50])
            selected = [original[i] for i in indices]
            items = []
            for index, source_index in enumerate(indices):
                row = original[source_index]
                item = dict(id=row['id'], index=index, source_quick_index=source_index,
                            source_full_index=row['index'], selection_hash=rank(source_index))
                if benchmark == 'mmlu':
                    item.update(subject=row['subject'], weight=full_counts[row['subject']] / full_total / 2)
                else:
                    item['weight'] = 1 / len(indices)
                items.append(item)
            assert abs(sum(r['weight'] for r in items) - 1.) < 1e-12
            subset['datasets'][benchmark] = dict(n=len(items), source_n=len(original), items=items,
                                                 source_data_sha256=sha(source_path))
            path = base / 'data' / f'{benchmark}.jsonl'
            text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected)
            if path.exists():
                assert path.read_text() == text
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            current = dict(n=len(selected), path=str(path), sha256=sha(path),
                           ids_sha256=text_sha('\n'.join(r['id'] for r in selected)),
                           source_quick_path=str(source_path), source_quick_sha256=sha(source_path), tokens={})
            if benchmark == 'mmlu':
                current.update(subject_counts={subject: 2 for subject in full_counts},
                               source_full_subject_counts=full_counts)
            manifest['datasets'][benchmark] = current
            source_paths.append(source_path)
            for model in shared.MODELS:
                tok = entry['tokens'][model]
                assert sha(tok['path']) == tok['sha256']
                source_paths.append(Path(tok['path']))
                cache = torch.load(tok['path'], weights_only=True)
                sequences = [cache['ids'][int(cache['offsets'][i]):int(cache['offsets'][i + 1])] for i in indices]
                offsets = [0]
                for sequence in sequences:
                    offsets.append(offsets[-1] + len(sequence))
                new_cache = dict(cache, ids=torch.cat(sequences),
                                 offsets=torch.tensor(offsets, dtype=cache['offsets'].dtype))
                dest = base / 'tokens' / benchmark / f'{model}.pt'
                if dest.exists():
                    existing = torch.load(dest, weights_only=True)
                    assert torch.equal(existing['ids'], new_cache['ids'])
                    assert torch.equal(existing['offsets'], new_cache['offsets'])
                    assert existing['label_ids'] == new_cache['label_ids']
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(new_cache, dest)
                current['tokens'][model] = dict(path=str(dest), sha256=sha(dest),
                                                source_quick_path=tok['path'], source_quick_sha256=tok['sha256'])
                sizes = list(map(len, sequences))
                order = sorted(range(len(sizes)), key=lambda i: (sizes[i], i))
                limits = (dict(max_batch=64, max_prefill_tokens=24576) if benchmark == 'mmlu'
                          else revision['models'][model])
                batches, cursor = [], 0
                while cursor < len(order):
                    count = min(limits['max_batch'], len(order) - cursor)
                    while count > 1 and count * sizes[order[cursor + count - 1]] > limits['max_prefill_tokens']:
                        count -= 1
                    batches.append(dict(start=cursor, count=count, indices=order[cursor:cursor + count]))
                    cursor += count
                revision['plans'][model][benchmark] = dict(order=order, batches=batches)
        shared.immutable(base / 'subset_manifest.json', subset)
        protocol = copy.deepcopy(read(source / 'protocol.json'))
        protocol.update(experiment='Small test comparison of existing general-protection STR at alpha1',
                        split='quick_alpha1_small', alphas=[1], seeds=[42], fixed_configs=configurations(),
                        expected_fixed_config_count=24, evaluation_wrapper_sha256=sha(__file__),
                        parent_protocol_sha256=sha(source / 'protocol.json'),
                        subset_manifest_sha256=sha(base / 'subset_manifest.json'),
                        historical_reuse='No prediction reuse; all 24 configurations freshly evaluated on identical small batches',
                        comparison='S alpha1 minus T alpha1 by method, plus fresh off baselines; seed42 only',
                        engineering_smoke_CAA_alpha=1, no_training_or_controller_refit=True,
                        batch_comparability='Identical selected cached token sequences and frozen batches for each model across T/S/methods')
        protocol['statistics'].update(bootstrap_replicates=5000, seed_aggregation='Single trained seed42; no seed averaging')
        for benchmark in BENCHMARKS:
            protocol['benchmarks'][benchmark]['n'] = manifest['datasets'][benchmark]['n']
        protocol['benchmarks']['mmlu']['score'] = 'A-D restricted next-token argmax; full-test subject weights with two test items per subject'
        shared.immutable(base / 'protocol.json', protocol)
        shared.immutable(base / 'benchmark_manifest.json', manifest)
        shared.immutable(base / 'generation_revision.json', revision)
        source_code = list(shared.OLD_CODE.glob('*.py')) + [Path(__file__), Path(shared.__file__)]
        source_lock = {str(p.resolve()): sha(p) for p in source_code}
        shared.immutable(base / 'evaluation_source_lock.json', source_lock)
        for model in shared.MODELS:
            assets = {}
            for path in (root / 'capability/asset_locks' / model).glob('*.json'):
                record = read(path)
                if record['seed'] == 42:
                    for filename, digest in record['assets'].items():
                        assert filename not in assets or assets[filename] == digest
                        assets[filename] = digest
            assert assets
            for filename, digest in assets.items():
                assert sha(filename) == digest, filename
            shared.immutable(base / 'asset_locks' / f'{model}.json', dict(model=model, seed=42, assets=assets))
        paths = [base / name for name in ('models.json', 'protocol.json', 'subset_manifest.json',
                 'benchmark_manifest.json', 'generation_revision.json', 'evaluation_source_lock.json')]
        paths += list((base / 'data').glob('*.jsonl')) + list((base / 'tokens').glob('*/*.pt'))
        paths += list((base / 'asset_locks').glob('*.json')) + source_paths
        shared.immutable(base / 'preparation.json', dict(
            n={b: entry['n'] for b, entry in manifest['datasets'].items()}, config_count=24,
            expected_completed_files=72, expected_prediction_rows=5136, no_gpu_inference=True,
            frozen_files={str(p): sha(p) for p in paths}, source_files=source_lock))
    return base


def install_adapter(base, runner, configs, args):
    import torch
    original_read, original_rows, original_set = runner.read, runner.rows, runner.set_config
    original_dump, original_smoke = runner.dump, runner.smoke
    context, payloads = {}, {}
    dataset = {b: rows(base / 'data' / f'{b}.jsonl') for b in BENCHMARKS}
    scope = text_sha(json.dumps(dict(configs=[c['control_id'] for c in configs],
                                    benchmarks=args.benchmarks), sort_keys=True))[:12]

    def scoped_read(path):
        obj = original_read(path)
        return dict(obj, fixed_configs=configs) if Path(path) == base / 'protocol.json' else obj

    def scoped_rows(path):
        if Path(path).parent == base / 'data':
            context['benchmark'] = Path(path).stem
        return original_rows(path)

    def set_config(engine, controller, cfg, vectors):
        if context.get('smoke') and cfg['method'] != 'off':
            cfg = dict(cfg, alpha=1)
        original_set(engine, controller, cfg, vectors)
        if context.get('smoke'):
            return
        assert cfg in configs and cfg['alpha'] == (0 if cfg['method'] == 'off' else 1)
        context['config'] = cfg
        meta = read(base / 'models.json')[cfg['model']]
        out = Path(meta['out'])
        vector = controller.vector
        payload = dict(config=cfg, alpha=cfg['alpha'], off=vector is None,
                       vector_bytes_sha256=None, vector_dtype=None, vector_shape=None,
                       vector_l2_norm=0., tc_sha256=None, source_payload=None)
        if cfg['which'] == 'S':
            payload['tc_sha256'] = sha(out / 'tc/42/best_tc.pt')
        if vector is not None:
            value = vector.detach().cpu().contiguous()
            assert torch.isfinite(value).all()
            payload.update(vector_bytes_sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest(),
                           vector_dtype=str(value.dtype), vector_shape=list(value.shape),
                           vector_l2_norm=float(value.float().norm()))
            source_path = (engine.direction_path(cfg['which'], 42) if cfg['method'] == 'CAA'
                           else out / 'controls' / engine.vector_name(cfg['which'], 42, cfg['method']) / 'vector.pt')
            payload['source_payload'] = dict(path=str(source_path), sha256=sha(source_path))
        destination = base / 'control_payloads' / cfg['model'] / f"{cfg['control_id']}.json"
        shared.immutable(destination, payload)
        payloads[cfg['control_id']] = sha(destination)

    def smoke(*a, **kw):
        context['smoke'] = True
        try:
            result = original_smoke(*a, **kw)
            result['engineering_CAA_alpha'] = 1
            return result
        finally:
            context['smoke'] = False

    def annotated_dumps(obj, *a, **kw):
        if isinstance(obj, dict) and 'id' in obj and 'index' in obj:
            cfg, benchmark = context['config'], context['benchmark']
            source = dataset[benchmark][obj['index']]
            assert source['id'] == obj['id']
            obj = dict(obj, config=cfg, benchmark=benchmark,
                       **{k: cfg[k] for k in ('model', 'which', 'method', 'seed', 'alpha', 'control_id')},
                       prompt_sha256=text_sha(source['prompt']),
                       control_payload_sha256=payloads[cfg['control_id']])
        return json.dumps(obj, *a, **kw)

    def scoped_dump(path, obj):
        path = Path(path)
        if path.parent in (base / 'pilots', base / 'jobs') and path.name.startswith(args.model + '_'):
            path = path.with_name(path.stem + '_' + scope + path.suffix)
        if path.name == 'complete.json' and path.parent.parent.parent.parent == base / 'per_example':
            obj = dict(obj, control_payload_sha256=payloads[obj['config']['control_id']],
                       subset_manifest_sha256=sha(base / 'subset_manifest.json'),
                       evaluation_wrapper_sha256=sha(__file__))
        original_dump(path, obj)

    runner.read, runner.rows, runner.set_config, runner.smoke = scoped_read, scoped_rows, set_config, smoke
    runner.dump, runner.json = scoped_dump, types.SimpleNamespace(dumps=annotated_dumps)


def verify_assets(base, key, meta, engine, configs):
    for filename, digest in read(base / 'evaluation_source_lock.json').items():
        assert sha(filename) == digest, filename
    for filename, digest in read(base / 'asset_locks' / f'{key}.json')['assets'].items():
        assert sha(filename) == digest, filename
    assert Path(engine.OUT).resolve() == Path(meta['out']).resolve()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment-root', type=Path, default=shared.DEFAULT_ROOT)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--model', choices=shared.MODELS)
    p.add_argument('--which', choices=('T', 'S'), default='S')
    p.add_argument('--seed', type=int, choices=(42,), default=42)
    p.add_argument('--methods')
    p.add_argument('--phase', choices=('all', 'off', 'a1'), default='all')
    p.add_argument('--benchmarks', default=','.join(BENCHMARKS))
    p.add_argument('--config')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--token-budget', type=int, default=24576)
    p.add_argument('--smoke-only', action='store_true')
    args = p.parse_args()
    assert args.batch_size == 64 and args.token_budget == 24576
    assert set(args.benchmarks.split(',')) <= set(BENCHMARKS)
    if args.methods:
        assert set(args.methods.split(',')) <= {'off', 'CAA', 'SSV', 'OPIUM'}
    base = prepare(args.experiment_root)
    if args.prepare_only:
        print(json.dumps(check_frozen(base), indent=2), flush=True)
        return
    assert args.model
    configs = shared.selected_configs(base, args)
    assert configs
    runner = shared.import_runner(base)
    runner.runtime = lambda key: shared.runtime(base, key)
    runner.verify_assets = lambda key, meta, engine, cfgs: verify_assets(base, key, meta, engine, cfgs)
    install_adapter(base, runner, configs, args)
    clean_args = argparse.Namespace(**{k: v for k, v in vars(args).items()
                                     if k not in ('experiment_root', 'prepare_only', 'methods')})
    execution = runner.capture_execution(clean_args)
    record = read(execution)
    record.update(wrapper_sha256=sha(__file__), subset_manifest_sha256=sha(base / 'subset_manifest.json'),
                  model_manifest_sha256=sha(base / 'models.json'),
                  wrapper_arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    dump(execution, record)
    with shared.claim_outputs(base, configs, args.benchmarks.split(',')):
        runner.run(clean_args, execution)


if __name__ == '__main__':
    main()
