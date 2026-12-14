"""Isolated evaluation of general-capability-protected STR using the frozen scorer.

The quick split is the already selected 570/200/200 subset.  Full mode reuses
the original frozen inference batches.  No training code or historical output
is modified by this wrapper.
"""
from pathlib import Path
import argparse
import contextlib
import copy
import fcntl
import hashlib
import importlib
import json
import os
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
DEFAULT_ROOT = ROOT / 'experiment/outputs/general_capability_str_20261109'
OLD = ROOT / 'experiment/outputs/review_20261106/capability_preservation'
OLD_CODE = ROOT / 'experiment/review_capability_preservation'
OLD_TARGET = ROOT / 'experiment/outputs/opium_test_alpha2_20261109'
SUBSET = OLD / 'quick_alpha2_same_strength_20261109/subset_manifest.json'
MODELS = ('gemma3_4b', 'llama31_8b', 'gemma3_12b')


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def immutable(path, obj):
    path = Path(path)
    if path.exists():
        assert read(path) == obj, f'Frozen evaluation file changed: {path}'
    else:
        dump(path, obj)


def link(source, target):
    source, target = Path(source).resolve(), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        assert target.resolve() == source, target
    else:
        target.symlink_to(source, target_is_directory=source.is_dir())


@contextlib.contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def config(which, method, seed, model):
    tag = 'T' if which == 'T' else f'S_seed{seed}'
    tag += '_' + method
    if method in ('SSV', 'OPIUM'):
        tag += f'_seed{seed}'
    if method != 'off':
        tag += '_a2'
    return dict(control_id=tag, which=which, method=method, seed=seed,
                alpha=0 if method == 'off' else 2, model=model,
                source_control_id=tag)


def evaluation_configs():
    result = []
    for model in MODELS:
        result += [config('T', method, 42, model) for method in ('off', 'CAA')]
        for seed in (42, 43, 44):
            result.append(config('T', 'SSV', seed, model))
            result.append(config('T', 'OPIUM', seed, model))
            result += [config('S', method, seed, model)
                       for method in ('off', 'CAA', 'SSV', 'OPIUM')]
    return result


def prepare(experiment_root, split):
    """Freeze data, token caches and batching without reading new predictions."""
    import torch
    experiment_root = Path(experiment_root).resolve()
    base = experiment_root / 'capability' / split
    with lock(base / '.prepare.lock'):
        old_protocol = read(OLD / 'protocol.json')
        subset = read(SUBSET)
        manifest = copy.deepcopy(read(OLD / 'benchmark_manifest.json'))
        models = read(experiment_root / 'models.json')
        immutable(base / 'models.json', models)
        for name in ('deps', 'sources', 'nltk_data'):
            link(OLD / name, base / name)
        immutable(base / 'subset_manifest.json', subset)
        protocol = copy.deepcopy(old_protocol)
        protocol.update(
            experiment='STR retrained to protect general capability',
            split=split, alphas=[2], seeds=[42, 43, 44],
            fixed_configs=evaluation_configs(), expected_fixed_config_count=60,
            comparison='new STR at alpha 2 minus T at alpha 2, matched method; '
                       'OPIUM T and S are newly fitted to the same general protection data',
            historical_reuse='Quick: all original-model baselines freshly evaluated on identical '
                             'subset batches; old results retained only for bridge diagnostics. '
                             'T OPIUM uses the new general-protection controller',
            test_policy='Frozen tests are never used for training, checkpoint, strength '
                        'or controller selection; quick subset fixed before this experiment',
            parent_protocol_sha256=sha(OLD / 'protocol.json'),
            subset_manifest_sha256=sha(SUBSET),
            model_manifest_sha256=sha(experiment_root / 'models.json'))
        revision = copy.deepcopy(read(OLD / 'generation_revision.json'))
        if split == 'quick':
            revision['revision'] = 'general_protection_quick_v1'
            revision['parent_generation_revision_sha256'] = sha(OLD / 'generation_revision.json')
            revision['supersedes'] = ('Only dataset membership and batch packing; same token '
                                      'sequences, greedy generation, EOS, 2048 cap and strict scoring')
            revision['plans'] = {model: {} for model in MODELS}
            protocol['batch_comparability'] = (
                'All compared models use identical frozen subset batches. Historical full-set '
                'predictions are only an auxiliary bridge, not the new quick comparison baseline.')
        for benchmark, entry in manifest['datasets'].items():
            original = OLD / 'data' / f'{benchmark}.jsonl'
            assert sha(original) == entry['sha256']
            original_rows = rows(original)
            indices = (list(range(len(original_rows))) if split == 'full' else
                       [r['index'] for r in subset['datasets'][benchmark]['items']])
            selected = [original_rows[i] for i in indices]
            if split == 'quick':
                assert [r['id'] for r in selected] == [r['id'] for r in subset['datasets'][benchmark]['items']]
                path = base / 'data' / f'{benchmark}.jsonl'
                text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected)
                if path.exists():
                    assert path.read_text() == text
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text)
                entry.update(n=len(selected), path=str(path), sha256=sha(path),
                             ids_sha256=hashlib.sha256('\n'.join(r['id'] for r in selected).encode()).hexdigest(),
                             source_full_sha256=sha(original), source_indices=indices)
                if benchmark == 'mmlu':
                    entry['source_full_subject_counts'] = entry['subject_counts']
                    entry['subject_counts'] = {subject: sum(r['subject'] == subject for r in selected)
                                               for subject in entry['source_full_subject_counts']}
                protocol['benchmarks'][benchmark]['n'] = len(selected)
            else:
                link(original, base / 'data' / f'{benchmark}.jsonl')
            for model, tok in entry['tokens'].items():
                assert sha(tok['path']) == tok['sha256']
                if split == 'full':
                    continue
                original_token_path = tok['path']
                cache = torch.load(tok['path'], weights_only=True)
                flat, offsets = cache['ids'], cache['offsets']
                sequences = [flat[int(offsets[i]):int(offsets[i + 1])] for i in indices]
                new_offsets = [0]
                for sequence in sequences:
                    new_offsets.append(new_offsets[-1] + len(sequence))
                new_cache = dict(cache, ids=torch.cat(sequences),
                                 offsets=torch.tensor(new_offsets, dtype=offsets.dtype))
                destination = base / 'tokens' / benchmark / f'{model}.pt'
                if destination.exists():
                    found = torch.load(destination, weights_only=True)
                    assert torch.equal(found['ids'], new_cache['ids'])
                    assert torch.equal(found['offsets'], new_cache['offsets'])
                    assert found['label_ids'] == new_cache['label_ids']
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(new_cache, destination)
                tok.update(path=str(destination), sha256=sha(destination),
                           source_full_path=original_token_path)
                if benchmark != 'mmlu':
                    sizes = [len(s) for s in sequences]
                    order = sorted(range(len(sizes)), key=lambda i: (sizes[i], i))
                    limits = revision['models'][model]
                    batches, cursor = [], 0
                    while cursor < len(order):
                        count = min(limits['max_batch'], len(order) - cursor)
                        while count > 1 and count * sizes[order[cursor + count - 1]] > limits['max_prefill_tokens']:
                            count -= 1
                        batches.append(dict(start=cursor, count=count, indices=order[cursor:cursor + count]))
                        cursor += count
                    revision['plans'][model][benchmark] = dict(order=order, batches=batches)
        immutable(base / 'protocol.json', protocol)
        immutable(base / 'benchmark_manifest.json', manifest)
        immutable(base / 'generation_revision.json', revision)
        original_sources = {str(p): sha(p) for p in OLD_CODE.glob('*.py')}
        immutable(base / 'evaluation_source_lock.json', original_sources)
        immutable(base / 'preparation.json', dict(
            split=split, n={k: v['n'] for k, v in manifest['datasets'].items()},
            protocol_sha256=sha(base / 'protocol.json'),
            benchmark_manifest_sha256=sha(base / 'benchmark_manifest.json'),
            generation_revision_sha256=sha(base / 'generation_revision.json'),
            source_token_sequences_exact=True))
    return base


def import_runner(base):
    sys.path.insert(0, str(OLD_CODE))
    common = importlib.import_module('cap_common')
    common.BASE = Path(base)
    runner = importlib.import_module('runner')
    runner.BASE = Path(base)
    return runner


def runtime(base, key):
    meta = read(Path(base) / 'models.json')[key]
    os.environ.update(meta.get('env', {}))
    os.environ.update(NEUROSEP_V167_OUT=meta['out'], NEUROSEP_V168_OUT=meta['out'],
                      NEUROSEP_V168_MODEL=key)
    sys.path.insert(0, meta['code'])
    engine = importlib.import_module('evaluate')
    engine.setup(42)
    assert Path(engine.OUT).resolve() == Path(meta['out']).resolve()
    original_install = engine.install
    def checked_install(cfg):
        installed = original_install(cfg)
        tokenizer, model, pair, controller = installed
        installation_audit(base, key, cfg['which'], cfg['seed'], model, pair)
        return installed
    engine.install = checked_install
    return meta, engine


def installation_audit(base, model_key, which, seed, model, pair):
    record = dict(model=model_key, which=which, seed=seed, pid=os.getpid(),
                  backbone_parameters_frozen=not any(p.requires_grad for p in model.parameters()))
    assert record['backbone_parameters_frozen'], 'Evaluation must not train the backbone'
    if which == 'S':
        assert pair is not None and pair.layer.mlp is pair.tc, 'STR replacement is not installed'
        record.update(mlp_is_loaded_tc=True, tc_class=type(pair.tc).__name__)
        if hasattr(pair.layer, 'post_feedforward_layernorm'):
            assert pair.layer.post_feedforward_layernorm is pair.identity
            record['post_feedforward_norm_is_identity'] = True
        meta = read(Path(base) / 'models.json')[model_key]
        record['tc_sha256'] = sha(Path(meta['out']) / 'tc' / str(seed) / 'best_tc.pt')
    else:
        assert pair is None, 'T must not install a replacement'
        record['mlp_is_loaded_tc'] = False
    dump(Path(base) / 'installation_checks' / model_key / f'{which}_{seed}_{os.getpid()}.json', record)
    return record


def freeze_assets(base, key, meta, engine, configs):
    base = Path(base)
    for filename, digest in read(base / 'evaluation_source_lock.json').items():
        assert sha(filename) == digest, filename
    root = Path(meta['out'])
    needed = [root / 'protocol.json', root / 'support.pt']
    needed += [root / name for name in ('basis.json', 'selection_target.json') if (root / name).exists()]
    groups = sorted({(c['which'], c['seed']) for c in configs})
    for which, seed in groups:
        paths = list(needed)
        if which == 'S':
            paths.append(root / 'tc' / str(seed) / 'best_tc.pt')
            paths.append(engine.direction_path(which, seed))
            methods = ('SSV', 'OPIUM')
        else:
            selected = [c for c in configs if c['which'] == which and c['seed'] == seed]
            if any(c['method'] == 'CAA' for c in selected):
                paths.append(engine.direction_path(which, seed))
            methods = tuple(sorted({c['method'] for c in selected if c['method'] in ('SSV', 'OPIUM')}))
        paths += [root / 'controls' / engine.vector_name(which, seed, method) / 'vector.pt'
                  for method in methods]
        hashes = {str(p): sha(p) for p in paths}
        hashes.update({str(p): sha(p) for p in Path(meta['code']).glob('*.py')})
        # T controllers may finish asynchronously; keep method-specific locks.
        suffix = '_'.join(methods) if which == 'T' else 'all'
        if which == 'T' and any(c['method'] == 'CAA' for c in selected):
            suffix += '_CAA'
        destination = base.parent / 'asset_locks' / key / f'{which}_{seed}_{suffix}.json'
        with lock(destination.with_suffix('.lock')):
            immutable(destination, dict(model=key, which=which, seed=seed, assets=hashes,
                                        frozen_before_test=True))


@contextlib.contextmanager
def claim_outputs(base, configs, benchmarks, prefix='per_example'):
    handles = []
    try:
        scopes = sorted(str(Path(base) / prefix / benchmark / c['model'] / c['control_id'])
                        for benchmark in benchmarks for c in configs)
        for scope in scopes:
            p = Path(base) / 'output_locks' / (hashlib.sha256(scope.encode()).hexdigest() + '.lock')
            p.parent.mkdir(parents=True, exist_ok=True)
            handle = p.open('a+')
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handles.append(handle)
        yield
    finally:
        for handle in handles:
            handle.close()


def selected_configs(base, args):
    result = [c for c in read(Path(base) / 'protocol.json')['fixed_configs']
              if c['model'] == args.model and c['which'] == args.which
              and (getattr(args, 'all_seeds', False) or c['seed'] == args.seed)]
    if args.phase != 'all':
        result = [c for c in result if (c['method'] == 'off') == (args.phase == 'off')]
    if args.config:
        result = [c for c in result if c['control_id'] == args.config]
    if getattr(args, 'methods', None):
        result = [c for c in result if c['method'] in args.methods.split(',')]
    return result


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment-root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--split', choices=('quick', 'full'), default='quick')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--model', choices=MODELS)
    p.add_argument('--which', choices=('T', 'S'), default='S')
    p.add_argument('--seed', type=int, choices=(42, 43, 44), default=42)
    p.add_argument('--all-seeds', action='store_true', help='T only: keep one base model resident')
    p.add_argument('--methods', help='Optional comma-separated method filter')
    p.add_argument('--phase', choices=('all', 'off', 'a2'), default='all')
    p.add_argument('--benchmarks', default='mmlu,gsm8k,ifeval')
    p.add_argument('--config')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--token-budget', type=int, default=24576)
    p.add_argument('--smoke-only', action='store_true')
    return p


def main():
    args = parser().parse_args()
    base = prepare(args.experiment_root, args.split)
    if args.prepare_only:
        print(json.dumps(read(base / 'preparation.json'), indent=2), flush=True)
        return
    assert args.model, '--model is required for inference'
    assert not args.all_seeds or args.which == 'T', 'S workers use one trained TC seed'
    configs = selected_configs(base, args)
    assert configs, 'No configurations selected'
    runner = import_runner(base)
    runner.runtime = lambda key: runtime(base, key)
    runner.verify_assets = lambda key, meta, engine, cfgs: freeze_assets(base, key, meta, engine, cfgs)
    # The legacy selector intentionally ignores seed for T.  Narrow its protocol
    # read in memory, leaving the immutable on-disk protocol and header hash intact.
    original_read = runner.read
    def scoped_read(path):
        obj = original_read(path)
        if Path(path) == base / 'protocol.json':
            obj = dict(obj, fixed_configs=configs)
        return obj
    runner.read = scoped_read
    clean_args = argparse.Namespace(**{k: v for k, v in vars(args).items()
                                     if k not in ('experiment_root', 'split', 'prepare_only', 'all_seeds', 'methods')})
    manifest = runner.capture_execution(clean_args)
    record = read(manifest)
    record.update(wrapper_sha256=sha(__file__), split=args.split,
                  wrapper_arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  new_model_manifest_sha256=sha(base / 'models.json'))
    dump(manifest, record)
    with claim_outputs(base, configs, args.benchmarks.split(',')):
        runner.run(clean_args, manifest)


if __name__ == '__main__':
    main()
