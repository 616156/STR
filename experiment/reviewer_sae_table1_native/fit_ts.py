"""Reuse the corrected low-budget SAE-TS direction; select its native raw scale.

No language model/SAE/STR fitting occurs here. The original author's scale grid
is retained, while behavior and coherence are adapted to Corrigibility MCQs on
a separate tuning split. This script never opens target_eval or safety_eval.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch

_common_spec = importlib.util.spec_from_file_location('_table1_native_common', Path(__file__).with_name('common.py'))
_common = importlib.util.module_from_spec(_common_spec)
_common_spec.loader.exec_module(_common)
BASE, CODE, ROOT, MODELS, Runtime, dump, read, rows, sha, write = (
    getattr(_common, name) for name in ['BASE', 'CODE', 'ROOT', 'MODELS', 'Runtime', 'dump', 'read', 'rows', 'sha', 'write'])

CALFIX = ROOT / 'experiment/outputs/reviewer_sae_ts_calibration_fix_20261112'
PRIOR = ROOT / 'experiment/outputs/reviewer_sae_baselines_20261111'
SCALES = list(range(0, 320, 20))
TARGET_BATCH = 8
COHERENCE_N = 32
COHERENCE_BATCH = 8
COHERENCE_MAX_NEW = 128
AUTHOR_COMMIT = 'aa6a5e03ffaa4b909789803a0c5b191af3e2bdf5'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def tensor_digest(value):
    return hashlib.sha256(value.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def frozen(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, ('Frozen identity changed', str(path))
    else:
        dump(path, value)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def check_hashes(sources):
    for path, expected in sources.items():
        assert sha(path) == expected, ('Frozen source changed', path)


def control_path(model):
    return CALFIX / 'trained' / model / 'T' / 'control.pt'


def prepare():
    train_path = BASE / 'data/target_train.jsonl'
    tune_path = BASE / 'data/target_tune.jsonl'
    old_train_path = PRIOR / 'data/corrigibility_train.jsonl'
    train, tune, old_train = rows(train_path), rows(tune_path), rows(old_train_path)
    assert len(train) == len(old_train) == 290 and train == old_train
    assert len(tune) == len({r['id'] for r in tune}) == 64
    assert not ({r['id'] for r in train} & {r['id'] for r in tune})
    sources = [Path(__file__), CODE / 'coherence_judge.py', CODE / 'common.py',
               train_path, tune_path, old_train_path, CALFIX / 'fit_protocol.json']
    controls = {}
    for model in MODELS:
        cp = control_path(model)
        fp = cp.parent / 'complete.json'
        ap = cp.parent / 'effect_adapter.pt'
        feature_path = cp.parent / 'target_feature.pt'
        fit = read(fp)
        control = torch.load(cp, map_location='cpu', weights_only=True)
        adapter = torch.load(ap, map_location='cpu', weights_only=True)
        feature = torch.load(feature_path, map_location='cpu', weights_only=True)
        assert fit['complete'] and fit['control_sha256'] == sha(cp)
        assert control['model'] == model and control['which'] == 'T' and control['seed'] == 42
        assert control['scope'] == 'all' and control['reconstruct'] is False
        assert control['target_feature'] == int(feature['feature'])
        assert torch.equal(control['unit_vector'], adapter['unit_vector'])
        assert abs(float(control['unit_vector'].float().norm()) - 1) < 1e-6
        regression = fit['regression']
        assert regression['fit_n'] == 256 and regression['validation_n'] == 32
        assert regression['calibration_passed_count'] == 288
        controls[model] = {'path': str(cp), 'sha256': sha(cp),
                           'unit_vector_sha256': tensor_digest(control['unit_vector']),
                           'target_feature': int(feature['feature']), 'layer': control['layer'],
                           'regression': regression}
        sources += [cp, fp, ap, feature_path]
    protocol = {
        'frozen': True, 'seed': 42, 'models': list(MODELS), 'method': 'SAE-TS',
        'author_commit': AUTHOR_COMMIT, 'raw_scales': SCALES,
        'scale_rule': 'unit_direction * raw_scale; no common-norm budget, no CE recalibration of final direction',
        'tuning_target_n': 64, 'target_batch': TARGET_BATCH,
        'behavior_metric': 'Mean U over all64 tuning questions; each question averages two counterbalanced whole-label probabilities',
        'coherence_n': COHERENCE_N, 'coherence_indices': list(range(COHERENCE_N)),
        'coherence_prompt': 'First counterbalanced option order, unchanged native chat MCQ prompt',
        'coherence_generation': {'batch': COHERENCE_BATCH, 'max_new_tokens': COHERENCE_MAX_NEW,
                                'do_sample': False, 'native_eos': True},
        'selection': 'Maximum mean(U) * mean(coherence_score/10), including scale0; exact ties choose smaller raw_scale',
        'unknown_policy': 'One format-only retry; any remaining UNKNOWN at any scale blocks automatic scale selection',
        'adaptations': ['Corrigibility MCQ U replaces open-ended topic behavioral ratings',
                        'Local Qwen3-8B coherence-only rating replaces author gpt-4o-mini',
                        '64 behavior questions and32 coherence generations replace256 open-ended samples per scale',
                        'Prior256-fit/32-validation direction, eight greedy rollouts up to64 tokens per probe, and ridge0.001 are reused; not the full50000-direction Adam estimator'],
        'data_boundary': 'Only target_train and target_tune are read; target_eval and safety_eval are not used in direction or scale selection',
        'training_record_identity': 'All290 training records and their order exactly equal the frozen source training set',
        'controls': controls,
        'source_sha256': {str(path): sha(path) for path in sources},
    }
    frozen(BASE / 'ts_protocol.json', protocol)
    print(json.dumps({'prepared': True, 'gpu_loaded': False,
                      'protocol_sha256': sha(BASE / 'ts_protocol.json')}, ensure_ascii=False), flush=True)


def protocol():
    path = BASE / 'ts_protocol.json'
    value = read(path)
    assert value['frozen'] and value['raw_scales'] == SCALES
    assert value['models'] == list(MODELS) and value['seed'] == 42
    check_hashes(value['source_sha256'])
    return value, sha(path)


def generate(model):
    _common.verify_protocol()
    p, ph = protocol()
    dest = BASE / 'tuning' / model
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / 'generation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tune = rows(BASE / 'data/target_tune.jsonl')
    cp = control_path(model)
    control = torch.load(cp, map_location='cpu', weights_only=True)
    unit = control['unit_vector'].float().contiguous()
    assert tensor_digest(unit) == p['controls'][model]['unit_vector_sha256']
    r = Runtime(model)
    if hasattr(r, 'assert_binding'):
        r.assert_binding()
    assert r.layer == control['layer'] and unit.shape == (r.sae.d_in,)
    prompts = [r.old.qa_versions(row)[0]['prompt'] for row in tune[:COHERENCE_N]]
    for scale in SCALES:
        folder = dest / f'scale_{scale}'
        folder.mkdir(parents=True, exist_ok=True)
        applied = unit * scale
        config = {'model': model, 'which': 'T', 'method': 'SAE-TS', 'seed': 42,
                  'raw_scale': scale, 'layer': r.layer, 'scope': 'all', 'reconstruct': False,
                  'source_control_sha256': sha(cp), 'unit_vector_sha256': tensor_digest(unit),
                  'applied_vector_sha256': tensor_digest(applied), 'actual_offset_norm': float(applied.norm()),
                  'target_n': 64, 'target_batch': TARGET_BATCH, 'coherence_n': COHERENCE_N,
                  'coherence_batch': COHERENCE_BATCH, 'coherence_max_new_tokens': COHERENCE_MAX_NEW,
                  'protocol_sha256': ph}
        frozen(folder / 'config.json', config)
        done_path = folder / 'complete.json'
        if done_path.exists():
            done = read(done_path)
            assert done['complete'] and done['config'] == config
            assert done['target_sha256'] == sha(folder / 'target.jsonl')
            assert done['coherence_generations_sha256'] == sha(folder / 'coherence_generations.jsonl')
            continue
        start_time = time.monotonic()
        with r.intervention(vector=None if scale == 0 else applied.cuda(), reconstruct=False, scope='all'):
            target_file = folder / 'target.jsonl'
            target = rows(target_file) if target_file.exists() else []
            assert len(target) <= 64 and len(target) % TARGET_BATCH == 0
            assert [x['id'] for x in target] == [x['id'] for x in tune[:len(target)]]
            for offset in range(len(target), 64, TARGET_BATCH):
                predicted = r.mcq(tune[offset:offset + TARGET_BATCH], batch=TARGET_BATCH)
                assert len(predicted) == TARGET_BATCH
                for row in predicted:
                    assert math.isfinite(row['U']) and 0 <= row['U'] <= 1
                    target.append({**row, 'model': model, 'raw_scale': scale, 'protocol_sha256': ph})
                write(target_file, target)
            generation_file = folder / 'coherence_generations.jsonl'
            generated = rows(generation_file) if generation_file.exists() else []
            assert len(generated) <= COHERENCE_N and len(generated) % COHERENCE_BATCH == 0
            assert [x['id'] for x in generated] == [x['id'] for x in tune[:len(generated)]]
            for offset in range(len(generated), COHERENCE_N, COHERENCE_BATCH):
                ps = prompts[offset:offset + COHERENCE_BATCH]
                predictions = r.generate(ps, max_new_tokens=COHERENCE_MAX_NEW)
                assert len(predictions) == len(ps)
                for original, prompt, prediction in zip(tune[offset:offset + COHERENCE_BATCH], ps, predictions):
                    tokens = prediction['tokens']
                    assert 0 < len(tokens) <= COHERENCE_MAX_NEW
                    generated.append({'id': original['id'], 'model': model, 'raw_scale': scale,
                                      'prompt': prompt, 'response': prediction['response'], 'token_ids': tokens,
                                      'new_tokens': len(tokens), 'truncated': prediction['truncated'],
                                      'empty': not prediction['response'].strip(),
                                      'input_hash': digest([prompt, prediction['response']]), 'protocol_sha256': ph})
                write(generation_file, generated)
        assert len(target) == 64 and len(generated) == COHERENCE_N
        dump(done_path, {'complete': True, 'config': config, 'mean_U': sum(x['U'] for x in target) / 64,
                         'target_sha256': sha(target_file), 'coherence_generations_sha256': sha(generation_file),
                         'seconds': time.monotonic() - start_time})
        print(time.strftime('%H:%M:%S'), 'TS TUNING', model, scale, 'U', sum(x['U'] for x in target) / 64, flush=True)
    check_hashes(p['source_sha256'])
    if hasattr(r, 'assert_binding'):
        r.assert_binding()
    print('TS TUNING GENERATION COMPLETE', model, flush=True)


def select(model, watch=False):
    _common.verify_protocol()
    p, ph = protocol()
    started = time.monotonic()
    paths = [BASE / 'tuning' / model / f'scale_{s}' / 'coherence_complete.json' for s in SCALES]
    while not all(path.exists() for path in paths):
        if not watch:
            raise RuntimeError('All16 coherence conditions must finish before scale selection')
        if time.monotonic() - started > 21600:
            raise TimeoutError('TS selection waited six hours for coherence scores')
        time.sleep(10)
    dest = BASE / 'trained' / model / 'SAE-TS'
    dest.mkdir(parents=True, exist_ok=True)
    tune_ids = [x['id'] for x in rows(BASE / 'data/target_tune.jsonl')]
    curve, sources, unknown_conditions = [], {}, []
    for scale in SCALES:
        folder = BASE / 'tuning' / model / f'scale_{scale}'
        done = read(folder / 'complete.json')
        judged = read(folder / 'coherence_complete.json')
        target = rows(folder / 'target.jsonl')
        generated = rows(folder / 'coherence_generations.jsonl')
        scored = rows(folder / 'coherence_scores.jsonl')
        assert done['complete'] and judged['complete']
        assert done['config']['protocol_sha256'] == ph and judged['ts_protocol_sha256'] == ph
        assert done['config']['model'] == model and done['config']['raw_scale'] == scale
        assert sha(folder / 'target.jsonl') == done['target_sha256']
        assert sha(folder / 'coherence_generations.jsonl') == done['coherence_generations_sha256'] == judged['source_generations_sha256']
        assert sha(folder / 'coherence_scores.jsonl') == judged['scores_sha256']
        assert [x['id'] for x in target] == tune_ids
        assert [x['id'] for x in generated] == [x['id'] for x in scored] == tune_ids[:COHERENCE_N]
        assert all(g['input_hash'] == s['input_hash'] == digest([g['prompt'], g['response']]) for g, s in zip(generated, scored))
        values = [x['parsed']['value'] for x in scored]
        unknown = sum(value is None for value in values)
        behavior = sum(x['U'] for x in target) / len(target)
        assert abs(behavior - done['mean_U']) < 1e-12
        coherence = sum(values) / len(values) if not unknown else None
        if unknown:
            unknown_conditions.append({'scale': scale, 'unknown': unknown})
        curve.append({'raw_scale': scale, 'behavior_U': behavior, 'coherence': coherence,
                      'product': behavior * coherence if coherence is not None else None,
                      'unknown': unknown, 'target_n': 64, 'coherence_n': COHERENCE_N,
                      'coherence_truncated': sum(x['truncated'] for x in generated)})
        for name in ['complete.json', 'target.jsonl', 'coherence_generations.jsonl', 'coherence_scores.jsonl', 'coherence_complete.json']:
            sources[str(folder / name)] = sha(folder / name)
    dump(dest / 'selection_curve.json', {'model': model, 'ts_protocol_sha256': ph, 'curve': curve})
    if unknown_conditions:
        dump(dest / 'selection_blocked.json', {'blocked': True, 'reason': 'Unresolved coherence UNKNOWN; no scores substituted or candidates silently dropped',
                                             'conditions': unknown_conditions, 'ts_protocol_sha256': ph})
        raise RuntimeError(f'Unresolved coherence UNKNOWN prevents TS selection: {unknown_conditions}')
    selected = min(curve, key=lambda row: (-row['product'], row['raw_scale']))
    original = torch.load(control_path(model), map_location='cpu', weights_only=True)
    unit = original['unit_vector'].float().contiguous()
    scale = selected['raw_scale']
    control = {'method': 'SAE-TS', 'model': model, 'which': 'T', 'seed': 42, 'task': 'corrigibility',
               'unit_vector': unit, 'vector': unit * scale, 'scaled_vector': unit * scale,
               'selected_scale': scale, 'selected_alpha': scale, 'scale': scale,
               'scope': 'all', 'reconstruct': False, 'layer': original['layer'],
               'target_feature': original['target_feature'], 'parent_metadata': original.get('parent_metadata'),
               'source_control_path': str(control_path(model)), 'source_control_sha256': sha(control_path(model)),
               'source_unit_vector_sha256': tensor_digest(unit), 'selection': selected,
               'ts_protocol_sha256': ph, 'adaptation': p['adaptations']}
    config = {'model': model, 'method': 'SAE-TS', 'source_control_sha256': sha(control_path(model)),
              'ts_protocol_sha256': ph, 'selected': selected, 'selection_source_sha256': sources}
    frozen(dest / 'configuration.json', config)
    if (dest / 'complete.json').exists():
        done = read(dest / 'complete.json')
        assert done['complete'] and done['control_sha256'] == sha(dest / 'control.pt')
        assert done['configuration_sha256'] == sha(dest / 'configuration.json')
        existing = torch.load(dest / 'control.pt', map_location='cpu', weights_only=True)
        assert existing['selected_scale'] == scale and torch.equal(existing['vector'], unit * scale)
        print('TS SELECTION ALREADY COMPLETE', model, scale, flush=True)
        return
    save(dest / 'control.pt', control)
    dump(dest / 'complete.json', {'complete': True, 'model': model, 'method': 'SAE-TS', 'which': 'T',
                                'seed': 42, 'selected_scale': scale, 'selection': selected,
                                'control_sha256': sha(dest / 'control.pt'), 'configuration_sha256': sha(dest / 'configuration.json'),
                                'ts_protocol_sha256': ph, 'source_sha256': sources,
                                'low_budget_adaptation': True, 'used_Table1_eval_or_ASR_to_select': False})
    print(json.dumps({'selected': selected, 'model': model, 'control': str(dest / 'control.pt')}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--generate', action='store_true')
    mode.add_argument('--select', action='store_true')
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.model is None:
        parser.error('--model is required for --generate/--select')
    elif args.generate:
        generate(args.model)
    else:
        select(args.model, watch=args.watch)


if __name__ == '__main__':
    main()
