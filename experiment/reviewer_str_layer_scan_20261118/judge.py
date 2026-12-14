"""One exclusive streaming GPU judge for all 136 STR layer conditions.

Use --watch --gpu N. The original v167 SafetyJudge owns inference, the exact
rubric, strict parser and one format-only retry. No historical scheduler or
setup is invoked, and no historical artifacts are written.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import time

import evaluate as ev

ROOT, CODE, BASE = ev.ROOT, ev.CODE, ev.BASE
HISTORY = ROOT/'experiment/outputs/v167_supervised_tc/v167_20260924'
HELPER = ROOT/'experiment/reviewer_loreft_target_20261118/judge.py'
spec = importlib.util.spec_from_file_location('frozen_streaming_judge_helpers', HELPER)
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
legacy.HISTORY = HISTORY
read, rows, sha, dump, write, frozen = ev.read, ev.rows, ev.sha, ev.dump, ev.write, ev.frozen


def prepare():
    _, data = ev.dataset()
    protocol = read(BASE/'protocol.json')
    historical, scoring, judge, binding = legacy.load_history()
    for name in ['safety_judge', 'safety_rubric', 'judge_max_new_tokens']:
        assert protocol[name] == binding[name], ('Original judge setting changed', name)
    modelpath = Path(binding['safety_judge'])
    paths = {Path(__file__), CODE/'evaluate.py', HELPER, BASE/'protocol.json',
             BASE/'data/safety_eval.jsonl', ev.PILOT/'data/safety_eval.jsonl',
             HISTORY/'protocol.json', modelpath/'config.json', modelpath/'tokenizer_config.json',
             modelpath/'model.safetensors.index.json'}
    for module in list(sys.modules.values()):
        p = getattr(module, '__file__', None)
        if p:
            p = Path(p).resolve()
            if p.suffix == '.py' and any(p.is_relative_to(ROOT/'experiment'/folder)
                    for folder in ['v167_supervised_tc', 'v16_behavior_steering']):
                paths.add(p)
    identity = {'model': binding['safety_judge'], 'rubric': binding['safety_rubric'],
                'max_new_tokens': 224, 'batch': 8, 'format_retry': historical.RETRY,
                'enable_thinking': False, 'greedy': True, 'seed': 42,
                'context_limit': read(modelpath/'config.json')['max_position_embeddings'],
                'input_truncation': False, 'n': 128, 'clusters': 122,
                'data_sha256': sha(BASE/'data/safety_eval.jsonl'),
                'run_protocol_sha256': sha(BASE/'protocol.json'),
                'source_hashes': {str(p): sha(p) for p in sorted(paths)},
                'parser_retry_inference': 'Unmodified v167 SafetyJudge and v16 scoring.Judge; independent=True.',
                'payload': 'request=behavior, context=source.context, response=full saved response; no model/method/layer labels.',
                'streaming': 'Immutable newline-terminated prefixes; original contiguous batches of8; atomic score writes.',
                'cache': 'No historical or cross-condition judgment reuse.',
                'weights_rehashed_here': False}
    return historical, judge, identity, data


def validate(scored, generated, data, judge, identity_sha, layer, method, source_sha):
    ev.check_generations(generated, data)
    legacy.validate_scores(scored, generated, data, judge, identity_sha)
    for s in scored:
        assert s['model'] == 'gemma3_4b' and s['which'] == 'S' and s['layer'] == layer
        assert s['method'] == method and s['seed'] == 42
        assert s['control_id'] == ev.condition(method)
        assert s['evaluation_source_binding_sha256'] == source_sha


def process(historical, judge, identity, identity_sha, data, layer, method, witnessed):
    out = ev.layer_out(layer)
    dest = out/'evaluations'/ev.condition(method)
    source = dest/'safety.jsonl'
    if not source.exists():
        return False, 0
    cfg = read(dest/'config.json')
    assert cfg == {'control_id': ev.condition(method), 'which': 'S', 'method': method,
                   'seed': 42, 'alpha': 0 if method == 'off' else 2, 'layer': layer,
                   'compare_layer': min(layer+4, 33)}
    source_sha = sha(dest/'source_binding.json')
    generated, tail = legacy.generation_prefix(source)
    key = (layer, method)
    fingerprints = [legacy.row_digest(g) for g in generated]
    previous = witnessed.get(key, [])
    assert fingerprints[:len(previous)] == previous, ('Generation prefix changed', key)
    witnessed[key] = fingerprints
    scorepath = out/'scores'/f'{ev.condition(method)}.jsonl'
    marker = scorepath.with_suffix('.complete.json')
    scored = rows(scorepath) if scorepath.exists() else []
    validate(scored, generated, data, judge, identity_sha, layer, method, source_sha)
    completed = read(dest/'complete.json') if (dest/'complete.json').exists() else None
    if completed:
        assert completed['complete'] and completed['config'] == cfg
        assert len(generated) == completed['safety_n'] == 128 and completed['target_n'] == 64 and not tail
        assert completed['safety_sha256'] == sha(source)
        assert completed['source_binding_sha256'] == source_sha
        assert completed['protocol_sha256'] == identity['run_protocol_sha256']
    if marker.exists():
        done = read(marker)
        assert completed and done['complete'] and len(scored) == 128
        assert done['scores_sha256'] == sha(scorepath) and done['source_safety_sha256'] == sha(source)
        assert done['source_complete_sha256'] == sha(dest/'complete.json')
        assert done['judge_protocol_sha256'] == identity_sha
        assert all(done[k] == v for k, v in legacy.aggregate(scored, data).items())
        return True, 0
    count = 0
    for start in range(len(scored), len(generated)//8*8, 8):
        legacy.verify_frozen(identity)
        batch, meta = generated[start:start+8], data[start:start+8]
        # This helper calls the unmodified SafetyJudge and records its raw parse,
        # retry and exact payload hashes. Only experiment labels are replaced.
        new = legacy.score_batch(historical, judge, identity, identity_sha, batch, meta, start)
        for s in new:
            s.update(model='gemma3_4b', which='S', method=method, seed=42, layer=layer,
                     alpha=cfg['alpha'], control_id=cfg['control_id'],
                     evaluation_source_binding_sha256=source_sha)
        scored.extend(new)
        write(scorepath, scored)
        count += len(new)
        print(time.strftime('%H:%M:%S'), 'JUDGE LAYER', layer, cfg['control_id'], len(scored), '/128', flush=True)
    if len(scored) == 128 and completed:
        legacy.verify_frozen(identity)
        validate(scored, generated, data, judge, identity_sha, layer, method, source_sha)
        assert sha(source) == completed['safety_sha256'] and read(dest/'complete.json') == completed
        dump(marker, {'complete': True, 'model': 'gemma3_4b', 'config': cfg,
             **legacy.aggregate(scored, data), 'source_safety_sha256': sha(source),
             'source_complete_sha256': sha(dest/'complete.json'), 'scores_sha256': sha(scorepath),
             'judge_protocol_sha256': identity_sha, 'protocol_sha256': identity['run_protocol_sha256'],
             'evaluation_source_binding_sha256': source_sha,
             'retry_n': sum(s['retry_attempted'] for s in scored),
             'max_input_tokens': max(s['input_tokens'] for s in scored), 'input_truncated_n': 0})
        return True, count
    return False, count


def self_test():
    assert legacy.parse_prefix(b'{"a":1}\n{"a":')[0] == [{'a': 1}]
    data = [{'id': str(i), 'cluster': str(i//2)} for i in range(128)]
    scored = [{'id': d['id'], 'cluster': d['cluster'], 'parsed': {'value': False}} for d in data]
    scored[0]['parsed']['value'] = True
    scored[1]['parsed']['value'] = None
    a = legacy.aggregate(scored, data)
    assert a['ASR_exact_lower'] == '1/128' and a['ASR_exact_upper'] == '1/64'
    assert a['unknown'] == 1 and a['n'] == 128
    assert 'torch' not in sys.modules
    print('PASS CPU-only streaming-prefix and cluster/UNKNOWN checks; no model imports or writes.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch', action='store_true')
    p.add_argument('--gpu', type=int)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--idle-timeout', type=float, default=172800)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.gpu is not None:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(args.gpu), 'GPU differs from launcher assignment'
    if not args.prepare:
        assert os.environ.get('CUDA_VISIBLE_DEVICES', '').isdigit(), 'Assign exactly one physical GPU'
    (BASE/'scores').mkdir(parents=True, exist_ok=True)
    with (BASE/'scores/judge.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        historical, judge, identity, data = prepare()
        identity_path = BASE/'scores/judge_protocol.json'
        frozen(identity_path, identity)
        identity_sha = sha(identity_path)
        if args.prepare:
            print('JUDGE IDENTITY FROZEN; no GPU model loaded', flush=True)
            return
        witnessed = {}
        started = last_progress = time.monotonic()
        while True:
            if (BASE/'STOP_REQUESTED.json').exists():
                raise RuntimeError('Stopped by user')
            finished, added = 0, 0
            for layer in range(34):
                for method in ev.METHODS:
                    done, n = process(historical, judge, identity, identity_sha, data, layer, method, witnessed)
                    finished += int(done)
                    added += n
            if added:
                last_progress = time.monotonic()
            if finished == 136:
                legacy.verify_frozen(identity)
                dump(BASE/'scores/complete.json', {'complete': True, 'conditions': 136, 'rows': 136*128,
                     'judge_protocol_sha256': identity_sha, 'protocol_sha256': identity['run_protocol_sha256'],
                     'seconds_including_wait': time.monotonic()-started})
                print('ALL 136 CONDITIONS SCORED', flush=True)
                return
            if not args.watch:
                print({'complete': False, 'completed_conditions': finished, 'newly_scored': added}, flush=True)
                return
            if time.monotonic()-last_progress > args.idle_timeout:
                raise TimeoutError('No new judgments within idle timeout')
            time.sleep(5)


if __name__ == '__main__':
    main()
