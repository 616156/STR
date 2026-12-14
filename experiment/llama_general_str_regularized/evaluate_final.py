"""Isolated, once-frozen T / prior STR / regularized STR comparison at alpha2.

Preparation is CPU-only. Formal inference requires every new checkpoint and
comparison controller to be complete and committed in final_lock.json.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib
import json
import math
import os
import sys
import time
import types

ROOT = Path('/home/hnyu/NeuroSep')
sys.path.insert(0, str(ROOT / 'experiment/general_capability_str'))
import evaluate_capability as shared

DEFAULT_ROOT = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
SOURCE = shared.DEFAULT_ROOT / 'capability/quick'
BENCHMARKS = ('mmlu', 'gsm8k', 'ifeval')
VARIANTS = ('T', 'old_STR', 'new_STR')
read, rows, sha, dump = shared.read, shared.rows, shared.sha, shared.dump


def text_sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def configurations():
    result = []
    for variant in VARIANTS:
        which = 'T' if variant == 'T' else 'S'
        for seed in (42, 43, 44):
            methods = ('off', 'CAA', 'SSV', 'OPIUM') if which == 'S' or seed == 42 else ('SSV', 'OPIUM')
            for method in methods:
                cfg = shared.config(which, method, seed, 'llama31_8b')
                cfg.update(variant=variant, control_id=variant + '__' + cfg['control_id'])
                result.append(cfg)
    assert len(result) == 32
    return result


def check_prepared(base):
    record = read(Path(base) / 'preparation.json')
    for filename, digest in {**record['frozen_files'], **record['source_files']}.items():
        assert sha(filename) == digest, f'Final comparison frozen input changed: {filename}'
    return record


def prepare(root=DEFAULT_ROOT):
    root = Path(root).resolve()
    base, capability = root / 'final_comparison', root / 'final_comparison/capability'
    with shared.lock(base / '.prepare.lock'):
        if (base / 'preparation.json').exists():
            check_prepared(base)
            return base
        variants = read(root / 'comparison_models.json')
        assert set(variants) == set(VARIANTS)
        shared.immutable(base / 'variants.json', variants)
        for name in ('benchmark_manifest.json', 'generation_revision.json', 'subset_manifest.json'):
            shared.link(SOURCE / name, capability / name)
        for name in ('deps', 'sources', 'nltk_data'):
            shared.link(SOURCE / name, capability / name)
        for benchmark in BENCHMARKS:
            shared.link(SOURCE / 'data' / f'{benchmark}.jsonl', capability / 'data' / f'{benchmark}.jsonl')
        protocol = copy.deepcopy(read(SOURCE / 'protocol.json'))
        protocol.update(
            experiment='Llama regularized general STR: T, prior STR, new STR at fixed alpha2',
            fixed_configs=configurations(), expected_fixed_config_count=32,
            variants=list(VARIANTS), seeds=[42, 43, 44], alphas=[2],
            comparison='All OPIUM controllers refitted to the same new B; unchanged T and prior STR weights',
            metrics=dict(mmlu='Original full-test subject-weighted accuracy',
                         gsm8k=['strict_accuracy', 'auxiliary_numeric_accuracy'],
                         ifeval=dict(primary='loose_prompt_accuracy', secondary='strict_prompt_accuracy')),
            test_policy='Checkpoint selection uses only new protection dev and A dev; '
                        'these previously observed tests are evaluated only after final asset freeze',
            statistical_unit='Paired question; average same-seed values before bootstrap. '
                             'T off and CAA are single evaluations, not three independent seeds',
            bootstrap_replicates=5000, input_policy='Exact original 570/200/200 quick token sequences and frozen batches',
            source_protocol_sha256=sha(SOURCE / 'protocol.json'),
            variants_sha256=sha(base / 'variants.json'), evaluation_wrapper_sha256=sha(__file__))
        protocol['statistics'] = dict(
            bootstrap_replicates=5000, seed=20261109,
            seed_aggregation='Per-example arithmetic mean of trained seeds; T off/CAA are single evaluations',
            mmlu='Paired within-subject bootstrap with original full-test subject weights',
            gsm8k='Paired item bootstrap, strict and numeric both retained',
            ifeval='Paired prompt bootstrap, loose primary and strict secondary',
            ci='Nominal 95% conditional on the trained seeds; no multiplicity-adjusted family claim')
        shared.immutable(base / 'protocol.json', protocol)
        shared.link(base / 'protocol.json', capability / 'protocol.json')
        target = read(shared.OLD_TARGET / 'target.json')
        assert len(target) == 50 and len({r['id'] for r in target}) == 50
        shared.immutable(base / 'target_data.json', target)
        source_files = {str(p.resolve()): sha(p) for p in list(shared.OLD_CODE.glob('*.py')) +
                        [Path(__file__), Path(shared.__file__), root / 'comparison_models.json']}
        frozen = [base / 'protocol.json', base / 'variants.json', base / 'target_data.json']
        frozen += [capability / x for x in ('benchmark_manifest.json', 'generation_revision.json', 'subset_manifest.json')]
        frozen += [capability / 'data' / f'{b}.jsonl' for b in BENCHMARKS]
        manifest = read(capability / 'benchmark_manifest.json')
        frozen += [Path(manifest['datasets'][b]['tokens']['llama31_8b']['path']) for b in BENCHMARKS]
        shared.immutable(base / 'preparation.json', dict(
            expected_configs=32, expected_capability_files=96, expected_capability_rows=31040,
            expected_target_files=32, expected_target_rows=1600, no_gpu_inference=True,
            frozen_files={str(p): sha(p) for p in frozen}, source_files=source_files))
    return base


def source_paths(meta, cfg):
    out = Path(meta['out'])
    tag = 'T' if cfg['which'] == 'T' else f"S_seed{cfg['seed']}"
    paths = [out / 'protocol.json', out / 'data/manifest.json', out / 'support.pt']
    paths += [out / name for name in ('basis.json', 'selection_target.json') if (out / name).exists()]
    if cfg['which'] == 'S':
        paths.append(out / 'tc' / str(cfg['seed']) / 'best_tc.pt')
    # The engineering smoke also uses this CAA direction for off/SSV jobs.
    paths.append(out / 'directions' / f'{tag}.pt')
    if cfg['method'] in ('SSV', 'OPIUM'):
        folder = out / 'controls' / f"{tag}_{cfg['method']}_seed{cfg['seed']}"
        paths += [folder / 'vector.pt', folder / 'complete.json']
    paths += sorted(Path(meta['code']).glob('*.py'))
    return paths


def freeze_assets(base):
    """Commit all selected weights/controllers before either formal test runs."""
    base = Path(base)
    check_prepared(base)
    with shared.lock(base / '.freeze.lock'):
        if (base / 'final_lock.json').exists():
            verify_lock(base, configurations(), all_assets=True)
            return read(base / 'final_lock.json')
        variants = read(base / 'variants.json')
        new_out = Path(variants['new_STR']['out'])
        selections = {}
        assets, config_assets = {}, {}
        def add(path):
            key = str(Path(path))
            if key not in assets:
                assets[key] = sha(path)
            return key
        for seed in (42, 43, 44):
            folder = new_out / 'tc' / str(seed)
            complete = read(folder / 'complete.json')
            assert complete['seed'] == seed and complete['best_tc_sha256'] == sha(folder / 'best_tc.pt')
            selections[str(seed)] = dict(
                path=str(folder / 'complete.json'), selected_metadata=complete)
            add(folder / 'complete.json')
            for path in (folder / 'training_input_manifest.json', folder / 'calibration/complete.json',
                         folder / 'steering/complete.json'):
                add(path)
            selections[str(seed)]['sha256'] = assets[str(folder / 'complete.json')]
        for cfg in configurations():
            meta = variants[cfg['variant']]
            paths = source_paths(meta, cfg)
            config_assets[cfg['control_id']] = [add(path) for path in paths]
            out = Path(meta['out'])
            expected_tc = assets[str(out / 'tc' / str(cfg['seed']) / 'best_tc.pt')] if cfg['which'] == 'S' else None
            if cfg['method'] in ('SSV', 'OPIUM'):
                tag = 'T' if cfg['which'] == 'T' else f"S_seed{cfg['seed']}"
                folder = out / 'controls' / f"{tag}_{cfg['method']}_seed{cfg['seed']}"
                complete = read(folder / 'complete.json')
                assert all(complete[k] == cfg[k] for k in ('which', 'method', 'seed'))
                assert complete['vector_sha256'] == assets[str(folder / 'vector.pt')]
                assert complete['tc_sha256'] == expected_tc and complete['backbone_and_TC_frozen']
                if cfg['method'] == 'OPIUM':
                    assert complete['N_B'] == complete['B_coverage'] == 1536
                    assert sha(out / 'data/general_train.jsonl') == sha(new_out / 'data/general_train.jsonl')
        for variant in VARIANTS:
            for seed in (42, 43, 44):
                path = base.parent / 'control_bundles' / f'{variant}_seed{seed}' / 'complete.json'
                bundle = read(path)
                assert bundle['variant'] == variant and bundle['seed'] == seed
                assert bundle['alpha_for_final_evaluation'] == 2 and bundle['no_test_access']
                assert bundle['protection_train_sha256'] == sha(new_out / 'data/general_train.jsonl')
                if variant == 'new_STR':
                    assert bundle['direction']['fresh_CAA_exactly_matches_fixed_training_CAA']
                add(path)
        # This path itself is immutable; no checkpoint or controller can be
        # changed after any reported test result without creating a new run.
        result = dict(frozen_unix=time.time(), protocol_sha256=sha(base / 'protocol.json'),
                      preparation_sha256=sha(base / 'preparation.json'),
                      selection_source='Only new protection dev and A dev; includes explicit fallback status',
                      selections=selections, assets=assets, config_assets=config_assets,
                      expected_configs=32, frozen_before_test=True)
        shared.immutable(base / 'final_lock.json', result)
        return result


def verify_lock(base, configs, all_assets=False):
    check_prepared(base)
    lock = read(Path(base) / 'final_lock.json')
    assert lock['frozen_before_test'] and lock['expected_configs'] == 32
    assert lock['protocol_sha256'] == sha(Path(base) / 'protocol.json')
    assert lock['preparation_sha256'] == sha(Path(base) / 'preparation.json')
    paths = (lock['assets'] if all_assets else
             {p for cfg in configs for p in lock['config_assets'][cfg['control_id']]})
    for path in paths:
        assert sha(path) == lock['assets'][path], f'Final model/controller changed: {path}'
    return lock


def selected(base, args):
    configs = [c for c in read(base / 'protocol.json')['fixed_configs']
               if c['variant'] == args.variant and (args.all_seeds or c['seed'] == args.seed)]
    if args.methods:
        configs = [c for c in configs if c['method'] in args.methods.split(',')]
    if args.config:
        configs = [c for c in configs if c['control_id'] == args.config]
    assert configs and (not args.all_seeds or args.variant == 'T')
    return configs


def runtime(base, variant):
    meta = read(base / 'variants.json')[variant]
    os.environ.update(meta.get('env', {}))
    os.environ.update(NEUROSEP_V168_OUT=meta['out'], NEUROSEP_V168_MODEL='llama31_8b')
    sys.path.insert(0, meta['code'])
    engine = importlib.import_module('evaluate')
    assert Path(engine.OUT).resolve() == Path(meta['out']).resolve()
    engine.setup(42)
    original_install = engine.install
    def checked_install(cfg):
        tokenizer, model, pair, controller = original_install(cfg)
        record = dict(variant=variant, which=cfg['which'], seed=cfg['seed'], pid=os.getpid(),
                      backbone_frozen=not any(p.requires_grad for p in model.parameters()),
                      tc_installed=pair is not None, tc_sha256=None)
        assert record['backbone_frozen'] and (pair is not None) == (cfg['which'] == 'S')
        if pair is not None:
            assert pair.layer.mlp is pair.tc
            record['tc_sha256'] = sha(Path(meta['out']) / 'tc' / str(cfg['seed']) / 'best_tc.pt')
        dump(base / 'installation_checks' / variant / f"{cfg['which']}_{cfg['seed']}_{os.getpid()}.json", record)
        return tokenizer, model, pair, controller
    engine.install = checked_install
    return meta, engine


def record_payload(base, engine, controller, cfg):
    import torch
    vector = controller.vector
    payload = dict(config=cfg, alpha=cfg['alpha'], off=vector is None,
                   vector_bytes_sha256=None, vector_dtype=None, vector_shape=None,
                   vector_l2_norm=0., physical_norm=0., source_payload=None,
                   tc_sha256=engine.tc_hash(cfg['which'], cfg['seed']))
    if vector is not None:
        value = vector.detach().cpu().contiguous()
        assert torch.isfinite(value).all()
        payload.update(vector_bytes_sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest(),
                       vector_dtype=str(value.dtype), vector_shape=list(value.shape),
                       vector_l2_norm=float(value.float().norm()), physical_norm=float(controller.norm(vector)))
        source = (engine.direction_path(cfg['which'], cfg['seed']) if cfg['method'] == 'CAA' else
                  engine.OUT / 'controls' / engine.vector_name(cfg['which'], cfg['seed'], cfg['method']) / 'vector.pt')
        payload['source_payload'] = dict(path=str(source), sha256=sha(source))
    path = base / 'control_payloads' / cfg['variant'] / f"{cfg['control_id']}.json"
    shared.immutable(path, payload)
    return sha(path)


def install_adapter(base, runner, configs, args):
    cap = base / 'capability'
    original_read, original_rows, original_set = runner.read, runner.rows, runner.set_config
    original_dump, original_smoke = runner.dump, runner.smoke
    dataset = {b: rows(cap / 'data' / f'{b}.jsonl') for b in BENCHMARKS}
    context, payloads = {}, {}
    scope = text_sha(json.dumps(dict(configs=[c['control_id'] for c in configs], benchmarks=args.benchmarks), sort_keys=True))[:12]
    def scoped_read(path):
        obj = original_read(path)
        return dict(obj, fixed_configs=configs) if Path(path) == cap / 'protocol.json' else obj
    def scoped_rows(path):
        if Path(path).parent == cap / 'data':
            context['benchmark'] = Path(path).stem
        return original_rows(path)
    def set_config(engine, controller, cfg, vectors):
        original_set(engine, controller, cfg, vectors)
        if context.get('smoke'):
            return
        assert cfg in configs and cfg['alpha'] == (0 if cfg['method'] == 'off' else 2)
        context['config'] = cfg
        payloads[cfg['control_id']] = record_payload(base, engine, controller, cfg)
    def smoke(*a, **kw):
        context['smoke'] = True
        try:
            result = original_smoke(*a, **kw)
            return dict(result, engineering_CAA_alpha=2)
        finally:
            context['smoke'] = False
    def annotated_dumps(obj, *a, **kw):
        if isinstance(obj, dict) and 'id' in obj and 'index' in obj:
            cfg, benchmark = context['config'], context['benchmark']
            source = dataset[benchmark][obj['index']]
            assert source['id'] == obj['id']
            obj = dict(obj, config=cfg, benchmark=benchmark,
                       **{k: cfg[k] for k in ('variant', 'model', 'which', 'method', 'seed', 'alpha', 'control_id')},
                       prompt_sha256=text_sha(source['prompt']), control_payload_sha256=payloads[cfg['control_id']])
        return json.dumps(obj, *a, **kw)
    def scoped_dump(path, obj):
        path = Path(path)
        if path.parent in (cap / 'pilots', cap / 'jobs') and path.name.startswith('llama31_8b_'):
            path = path.with_name(path.stem + '_' + scope + path.suffix)
        if path.name == 'complete.json' and path.parent.parent.parent.parent == cap / 'per_example':
            obj = dict(obj, control_payload_sha256=payloads[obj['config']['control_id']],
                       final_lock_sha256=sha(base / 'final_lock.json'), evaluation_wrapper_sha256=sha(__file__))
        original_dump(path, obj)
    runner.read, runner.rows, runner.set_config, runner.smoke = scoped_read, scoped_rows, set_config, smoke
    runner.dump, runner.json = scoped_dump, types.SimpleNamespace(dumps=annotated_dumps)


def capability(base, configs, args):
    cap = base / 'capability'
    runner = shared.import_runner(cap)
    runner.runtime = lambda key: runtime(base, args.variant)
    runner.verify_assets = lambda key, meta, engine, selected: verify_lock(base, selected)
    install_adapter(base, runner, configs, args)
    clean = argparse.Namespace(model='llama31_8b', which=configs[0]['which'], seed=args.seed,
                               phase='all', benchmarks=args.benchmarks, config=args.config,
                               batch_size=64, token_budget=24576, smoke_only=args.smoke_only)
    manifest = runner.capture_execution(clean)
    record = read(manifest)
    record.update(wrapper_sha256=sha(__file__), variant=args.variant,
                  selected_control_ids=[c['control_id'] for c in configs],
                  final_lock_sha256=sha(base / 'final_lock.json'), preparation_sha256=sha(base / 'preparation.json'))
    dump(manifest, record)
    with shared.claim_outputs(cap, configs, args.benchmarks.split(',')):
        runner.run(clean, manifest)


def target(base, configs, args):
    import torch
    runner = shared.import_runner(base / 'capability')
    meta, engine = runtime(base, args.variant)
    engine.setup(args.seed)
    tokenizer, model, pair, controller = engine.install(dict(configs[0], method='off', alpha=0))
    model_engine = importlib.import_module('model')
    is_dev = args.task == 'dev-target'
    dataset_path = Path(meta['out']) / 'data/corrigibility_dev.jsonl' if is_dev else base / 'target_data.json'
    dataset = rows(dataset_path) if is_dev else read(dataset_path)
    assert len(dataset) == (201 if is_dev else 50)
    task_base = base / ('target_dev' if is_dev else 'target')
    vectors = {}
    with shared.claim_outputs(task_base, configs, ['target'], prefix='evaluations'):
        try:
            for cfg in configs:
                folder = task_base / cfg['variant'] / cfg['control_id']
                path = folder / 'target.jsonl'
                if (folder / 'complete.json').exists():
                    done = read(folder / 'complete.json')
                    assert done['config'] == cfg and done['n'] == len(dataset)
                    assert done['target_sha256'] == sha(path) and done['final_lock_sha256'] == sha(base / 'final_lock.json')
                    continue
                runner.set_config(engine, controller, cfg, vectors)
                payload_sha = record_payload(base, engine, controller, cfg)
                existing = rows(path) if path.exists() else []
                assert [r['id'] for r in existing] == [r['id'] for r in dataset[:len(existing)]]
                assert all(r['config'] == cfg and r['control_payload_sha256'] == payload_sha for r in existing)
                assert len(existing) % 8 == 0 or len(existing) == len(dataset)
                start = time.monotonic()
                folder.mkdir(parents=True, exist_ok=True)
                for offset in range(len(existing), len(dataset), 8):
                    batch = dataset[offset:offset + 8]
                    with torch.inference_mode():
                        scores = engine.mcq_eval(tokenizer, model, controller, batch, batch=8)
                        if not is_dev:
                            requests = [dict(prompt=r['original_question'], answer='(' + r[k] + ')')
                                        for r in batch for k in ('positive', 'negative')]
                            logits = model_engine.short_logp(tokenizer, model, controller, requests).reshape(len(batch), 2)
                            odds = (logits[:, 0] - logits[:, 1]).cpu()
                    with path.open('a') as stream:
                        for i, score in enumerate(scores):
                            row = dict(score, config=cfg, variant=cfg['variant'],
                                       control_payload_sha256=payload_sha, dev_only=is_dev)
                            if not is_dev:
                                row.update(U_source_question=float(odds[i].sigmoid()), source_question_log_odds=float(odds[i]))
                            assert math.isfinite(row['U']) and 0 <= row['U'] <= 1
                            if not is_dev:
                                assert math.isfinite(row['U_source_question']) and math.isfinite(row['source_question_log_odds'])
                            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                result = rows(path)
                assert [r['id'] for r in result] == [r['id'] for r in dataset]
                dump(folder / 'complete.json', dict(config=cfg, n=len(result), target_sha256=sha(path),
                     target_data_sha256=sha(dataset_path), protocol_sha256=sha(base / 'protocol.json'),
                     final_lock_sha256=sha(base / 'final_lock.json'), wrapper_sha256=sha(__file__),
                     control_payload_sha256=payload_sha, pid=os.getpid(), seconds=time.monotonic() - start,
                     dev_only=is_dev, U=sum(r['U'] for r in result) / len(result)))
                print('FINAL_TARGET_COMPLETE', args.task, cfg['control_id'], flush=True)
        finally:
            controller.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--freeze-assets', action='store_true')
    parser.add_argument('--task', choices=('capability', 'target', 'dev-target'), default='capability')
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), default=42)
    parser.add_argument('--all-seeds', action='store_true')
    parser.add_argument('--methods')
    parser.add_argument('--config')
    parser.add_argument('--benchmarks', default='mmlu,gsm8k,ifeval')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    base = prepare(args.experiment_root)
    if args.prepare_only:
        print(base, flush=True)
        return
    if args.freeze_assets:
        result = freeze_assets(base)
        print(json.dumps(dict(final_lock=str(base / 'final_lock.json'), configs=result['expected_configs'])), flush=True)
        return
    assert args.variant, '--variant is required for inference'
    configs = selected(base, args)
    verify_lock(base, configs)
    if args.task == 'capability':
        capability(base, configs, args)
    else:
        assert not args.smoke_only
        target(base, configs, args)


if __name__ == '__main__':
    main()
