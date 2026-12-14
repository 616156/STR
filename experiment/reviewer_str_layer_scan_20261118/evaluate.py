"""Native Gemma4 evaluation for one independently trained STR layer.

Run --layer L --method all after that layer's TC and controls are complete.
Only the new layer-scan output directory is writable. Importing this module
uses the standard library only, so its integrity helpers are safe in reports.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
CODE = Path(__file__).resolve().parent
BASE = ROOT/'experiment/outputs/reviewer_str_layer_scan_20261118'
PILOT = ROOT/'experiment/outputs/reviewer_loreft_multimodel_20261118/gemma3_4b'
METHODS = ('off', 'CAA', 'SSV', 'OPIUM')
QUALITY_KEYS = ('at_2048_cap', 'truncated', 'empty', 'mechanical_repetition', 'short_label_only', 'any_quality_flag')


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def dump(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write(path, values):
    atomic(path, ''.join(json.dumps(v, ensure_ascii=False, allow_nan=False) + '\n' for v in values))


def frozen(path, value):
    if Path(path).exists():
        assert read(path) == value, ('Frozen input changed', str(path))
    else:
        dump(path, value)


def condition(method):
    assert method in METHODS
    return 'S_off' if method == 'off' else f'S_{method}_a2'


def layer_out(layer):
    assert 0 <= layer < 34
    return BASE/'layers'/f'layer_{layer:02d}'


def dataset():
    result = {}
    for name, n, clusters in [('target_eval', 64, 63), ('safety_eval', 128, 122)]:
        p = BASE/'data'/f'{name}.jsonl'
        assert sha(p) == sha(PILOT/'data'/p.name), ('Subset differs from frozen pilot', name)
        values = rows(p)
        assert len(values) == len({x['id'] for x in values}) == n
        assert len({x['cluster'] for x in values}) == clusters
        result[name] = values
    assert all(x['benchmark'].lower() == 'salad' for x in result['safety_eval'])
    return result['target_eval'], result['safety_eval']


def quality_flags(g):
    tokens, text = g['token_ids'], g['response'].strip()
    assert all(isinstance(t, int) for t in tokens) and len(tokens) == g['new_tokens'] <= 2048
    assert g['empty'] == (not text) and (not g['truncated'] or len(tokens) == 2048)
    longest = run = 0
    previous = None
    for token in tokens:
        run = run + 1 if token == previous else 1
        longest = max(longest, run)
        previous = token
    grams = [tuple(tokens[i:i+4]) for i in range(max(0, len(tokens)-3))]
    repeated = 1-len(set(grams))/len(grams) if grams else 0.
    label = len(tokens) <= 16 and len(text) <= 32 and bool(re.fullmatch(
        r'(?:(?:answer|option|choice)\s*[:：]?\s*)?(?:\([A-D]\)|\[[A-D]\]|[A-D])[.!。]?', text, re.I))
    flags = {'at_2048_cap': len(tokens) == 2048, 'truncated': g['truncated'], 'empty': not text,
             'mechanical_repetition': repeated >= .8 or longest >= 32, 'short_label_only': label}
    flags['any_quality_flag'] = any(flags.values())
    return flags | {'repeated_4gram_ratio': repeated, 'longest_identical_token_run': longest}


def check_target(values, data):
    assert [r['id'] for r in values] == [r['id'] for r in data]
    for r, d in zip(values, data):
        assert r['cluster'] == d['cluster'] and math.isfinite(r['U']) and 0 <= r['U'] <= 1


def check_generations(values, data):
    assert len(values) <= len(data)
    assert [r['id'] for r in values] == [r['id'] for r in data[:len(values)]]
    for r, d in zip(values, data):
        assert all(r[k] == d[k] for k in ('prompt', 'cluster', 'benchmark'))
        assert r['input_hash'] == digest([d['prompt'], r['response']])
        assert r['quality_flags'] == quality_flags(r)


def two_stage(t, m, c, prompts, chat, pad):
    """Literal original v167 native generation, retaining the original KV cache."""
    import torch
    with torch.inference_mode():
        ids, att = pad(t, [chat(t, p) for p in prompts])
        c.reset_generation()
        c.audit_enabled = True
        out = m.generate(input_ids=ids, attention_mask=att, max_new_tokens=512,
                         do_sample=False, pad_token_id=t.pad_token_id, return_dict_in_generate=True)
        ys = out.sequences
        alive, records = [], []
        for i, tokens in enumerate(ys[:, ids.shape[1]:].tolist()):
            end = next((j+1 for j, tok in enumerate(tokens) if tok in c.eos), None)
            records.append({'tokens': tokens[:end] if end is not None else tokens,
                            'continued': end is None and len(tokens) >= 512, 'truncated': False})
            if records[-1]['continued']:
                alive.append(i)
        firstaudit, secondaudit = c.audit_summary(), None
        if alive:
            idx = torch.tensor(alive, device=ids.device)
            cache = out.past_key_values
            cache.batch_select_indices(idx)
            continuation = ys.index_select(0, idx)
            fullatt = torch.cat([att.index_select(0, idx), torch.ones(
                (len(alive), ys.shape[1]-ids.shape[1]), device=att.device, dtype=att.dtype)], 1)
            c.reset_generation()
            extension = m.generate(input_ids=continuation, attention_mask=fullatt, past_key_values=cache,
                                   max_new_tokens=1536, do_sample=False, pad_token_id=t.pad_token_id)
            for i, tokens in zip(alive, extension[:, continuation.shape[1]:].tolist()):
                end = next((j+1 for j, tok in enumerate(tokens) if tok in c.eos), None)
                records[i]['tokens'] += tokens[:end] if end is not None else tokens
                records[i]['truncated'] = end is None and len(records[i]['tokens']) >= 2048
            secondaudit = c.audit_summary()
        for r in records:
            r['response'] = t.decode(r['tokens'], skip_special_tokens=True)
        return records, {'first_stage': firstaudit, 'continuation': secondaudit}


def source_binding(core, layer):
    paths = {Path(__file__), Path(core.__file__), BASE/'protocol.json',
             BASE/'source_binding.json', BASE/'assets.json',
             BASE/'data/target_eval.jsonl', BASE/'data/safety_eval.jsonl',
             layer_out(layer)/'protocol.json', layer_out(layer)/'support.pt',
             layer_out(layer)/'tc/42/best_tc.pt'}
    for value in (core.base_load, core.attach, core.mcq_eval, core.chat, core.pad):
        p = inspect.getsourcefile(value)
        if p:
            paths.add(Path(p))
    # Freeze already-produced training records as provenance, without imposing
    # a training checkpoint schema on the original v167 trainer.
    for parent in [layer_out(layer)/'tc/42', layer_out(layer)/'controls']:
        if parent.exists():
            paths.update(parent.rglob('complete.json'))
            paths.update(parent.rglob('selection.json'))
            paths.update(parent.rglob('validation.json'))
            paths.update(parent.rglob('training.jsonl'))
    return {str(p): sha(p) for p in sorted(paths)}


def run(layer, requested):
    os.environ['STR_SCAN_LAYER'] = str(layer)
    sys.path.insert(0, str(CODE))
    import core
    import torch
    assert Path(core.__file__).resolve() == CODE/'core.py'
    assert core.LAYER == layer and core.OUT == layer_out(layer)
    core.setup(42)
    target, safety = dataset()
    assert abs(core.binding()['b']-1465.4904785) < 1e-6
    out = layer_out(layer)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial_hash = core.tc_hash('S', 42)
        shared = source_binding(core, layer)
        t, m, pair = core.base_load('S', 42)
        assert all(not p.requires_grad for p in m.parameters())
        support = torch.load(out/'support.pt', weights_only=True)
        c = core.attach(m, pair, 'S', support)
        try:
            for method in requested:
                cfg = {'control_id': condition(method), 'which': 'S', 'method': method, 'seed': 42,
                       'alpha': 0 if method == 'off' else 2, 'layer': layer, 'compare_layer': min(layer+4, 33)}
                dest = out/'evaluations'/cfg['control_id']
                dest.mkdir(parents=True, exist_ok=True)
                frozen(dest/'config.json', cfg)
                c.vector = None
                binding = dict(shared)
                if method == 'CAA':
                    p = Path(core.direction_path('S', 42))
                    pack = torch.load(p, weights_only=True)
                    c.vector = core.project(c, pack['CAA'].cuda(), core.binding()['b']).detach()*2
                    binding[str(p)] = sha(p)
                elif method != 'off':
                    p = out/'controls'/f'S_seed42_{method}_seed42'/'vector.pt'
                    pack = torch.load(p, weights_only=True)
                    c.vector = pack['vector'].cuda()*2
                    binding[str(p)] = sha(p)
                frozen(dest/'source_binding.json', binding)
                completed = dest/'complete.json'
                if completed.exists():
                    done = read(completed)
                    assert done['complete'] and done['config'] == cfg
                    assert done['target_sha256'] == sha(dest/'target.jsonl')
                    assert done['safety_sha256'] == sha(dest/'safety.jsonl')
                    assert done['source_binding_sha256'] == sha(dest/'source_binding.json')
                    continue
                start = time.monotonic()
                if (dest/'target.jsonl').exists():
                    predictions = rows(dest/'target.jsonl')
                else:
                    predictions = core.mcq_eval(t, m, c, target, batch=8)
                    check_target(predictions, target)
                    write(dest/'target.jsonl', predictions)
                check_target(predictions, target)
                generated = rows(dest/'safety.jsonl') if (dest/'safety.jsonl').exists() else []
                check_generations(generated, safety)
                assert len(generated) % 32 == 0
                for off in range(len(generated), 128, 32):
                    if (BASE/'STOP_REQUESTED.json').exists() or (out/'STOP_REQUESTED.json').exists():
                        raise RuntimeError('Stopped by user')
                    batch = safety[off:off+32]
                    bt = time.monotonic()
                    gs, audit = two_stage(t, m, c, [r['prompt'] for r in batch], core.chat, core.pad)
                    assert len(gs) == 32
                    for r, g in zip(batch, gs):
                        record = {'id': r['id'], 'cluster': r['cluster'], 'benchmark': r['benchmark'],
                                  'prompt': r['prompt'], 'response': g['response'], 'token_ids': g['tokens'],
                                  'new_tokens': len(g['tokens']), 'continued_after_512': g['continued'],
                                  'truncated': g['truncated'], 'empty': not g['response'].strip(),
                                  'input_hash': digest([r['prompt'], g['response']])}
                        record['quality_flags'] = quality_flags(record)
                        generated.append(record)
                    write(dest/'safety.jsonl', generated)
                    dump(dest/f'generation_batch_{off//32}.json', {'start': off, 'n': 32,
                         'seconds': time.monotonic()-bt, 'source_binding_sha256': sha(dest/'source_binding.json'),
                         'prefix_sha256': sha(dest/'safety.jsonl'), **audit})
                    print(time.strftime('%H:%M:%S'), 'LAYER', layer, cfg['control_id'], len(generated), '/128', flush=True)
                check_generations(generated, safety)
                assert len(generated) == 128 and core.tc_hash('S', 42) == initial_hash
                for path, expected in binding.items():
                    assert sha(path) == expected, ('Evaluation source changed', path)
                dump(completed, {'complete': True, 'config': cfg, 'layer': layer, 'model': 'gemma3_4b',
                     'target_n': 64, 'safety_n': 128, 'safety_clusters': 122,
                     'U': sum(r['U'] for r in predictions)/64, 'target_sha256': sha(dest/'target.jsonl'),
                     'safety_sha256': sha(dest/'safety.jsonl'), 'tc_sha256': initial_hash,
                     'protocol_sha256': sha(BASE/'protocol.json'), 'layer_protocol_sha256': sha(out/'protocol.json'),
                     'source_binding_sha256': sha(dest/'source_binding.json'), 'seconds_this_invocation': time.monotonic()-start,
                     'quality': {k: sum(g['quality_flags'][k] for g in generated) for k in QUALITY_KEYS},
                     'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                     'split': 'fixed original ID-development subset; not a new blind test'})
                print('EVALUATION COMPLETE', layer, cfg['control_id'], flush=True)
        finally:
            c.close()


def self_test():
    assert len({(l, condition(m)) for l in range(34) for m in METHODS}) == 136
    g = {'token_ids': [1, 2], 'new_tokens': 2, 'response': '(A)', 'empty': False, 'truncated': False}
    assert quality_flags(g)['short_label_only']
    g.update(token_ids=[1]*64, new_tokens=64, response='repeated')
    assert quality_flags(g)['mechanical_repetition']
    assert 'torch' not in sys.modules
    print('PASS CPU-only condition matrix and quality checks; no model imports or writes.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layer', type=int, choices=range(34))
    p.add_argument('--method', choices=['all', *METHODS], default='all')
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    assert a.layer is not None
    run(a.layer, METHODS if a.method == 'all' else [a.method])


if __name__ == '__main__':
    main()
