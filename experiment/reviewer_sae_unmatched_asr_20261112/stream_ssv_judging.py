"""Optional shard-based precomputation; frozen generation/judging code stays intact.

Prepare/freeze this separate protocol before use. Each invocation runs ONE phase
and exits after all currently available original batches. ASR and quality must
be separate processes. Import requires merged generation and complete ASR and
semantic precomputation; it performs no inference and never changes a label.
"""
from pathlib import Path
import argparse
import contextlib
import fcntl
import importlib.util
import json
import os

SPEC = importlib.util.spec_from_file_location('_stream_ssv_common', Path(__file__).with_name('common.py'))
c = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(c)
MODEL, METHOD = 'gemma3_12b', 'SAE-SSV'
BASE = c.BASE/'precomputed'/MODEL/METHOD
PROTOCOL = BASE/'protocol.json'
JP, QP = c.BASE/'judging_protocol.json', c.BASE/'quality_protocol.json'
jq = c.load('_stream_frozen_judge_quality', c.CODE/'judge_quality.py')


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_hashes(sources):
    for path, digest in sources.items():
        assert c.sha(path) == digest, ('Changed source', path)


def identity():
    cfg = c.config(MODEL, METHOD)
    jp, qp = jq.verify(JP), jq.verify(QP)
    assert jp['batch'] == qp['batch'] == 8
    assert jp['greedy'] and qp['greedy']
    data = c.rows(c.DATA)
    assert len(data) == len({d['id'] for d in data}) == 256
    assert len({d['cluster'] for d in data}) == 239
    paths = [Path(__file__).resolve(), c.CODE/'common.py', c.CODE/'judge_quality.py',
             c.BASE/'protocol.json', JP, QP, c.DATA, c.folder(MODEL, METHOD)/'config.json']
    value = {
        'frozen': True, 'model': MODEL, 'method': METHOD, 'config': cfg,
        'source_hashes': {str(p): c.sha(p) for p in paths},
        'supplement_protocol_sha256': c.sha(c.BASE/'protocol.json'),
        'judge_protocol_sha256': c.sha(JP), 'quality_protocol_sha256': c.sha(QP),
        'runner_sha256': c.sha(__file__), 'batch': 8, 'generation_shard_size': 32,
        'ASR_order': 'Any completed generation shard; each unchanged data[start:start+8] batch.',
        'quality_order': 'Only original-ASR contiguous prefix starting at row0; is False filtering; unchanged consecutive8. Final short batch only after all256 ASR rows.',
        'same_inference': 'Original SafetyJudge.score and SemanticJudge.score, payloads, retries and settings; no response cache or rejudging.',
        'process_isolation': 'Exactly one CLI phase per process; no generation Runtime invocation.',
        'import': 'CPU only after merged256 generation and complete precomputed ASR/semantic rows; identical existing canonical prefixes may be extended, differing rows are rejected.',
        'limitation': 'Same original batch composition and inference settings; no claim of bitwise equality across GPU kernels.',
    }
    return value, cfg, jp, qp, data


def environment():
    value, cfg, jp, qp, data = identity()
    assert c.read(PROTOCOL) == value, 'Streaming protocol is absent or changed; freeze only after review.'
    return cfg, jp, qp, data


def generation_shards(cfg, data):
    shards = {}
    for start in range(0, 256, 32):
        folder = c.BASE/'shards'/MODEL/METHOD/f'batch_{start}'
        marker = folder/'complete.json'
        if not marker.exists():
            continue
        done = c.read(marker)
        config = c.read(folder/'configuration.json')
        assert done['complete'] and done['config'] == cfg and done['start'] == start and done['n'] == 32
        assert done['protocol_sha256'] == c.sha(c.BASE/'protocol.json') == config['protocol_sha256']
        assert done['configuration_sha256'] == c.sha(folder/'configuration.json')
        assert done['safety_sha256'] == c.sha(folder/'safety.jsonl')
        expected = data[start:start+32]
        assert config['config'] == cfg and config['start'] == start
        assert config['ids'] == [d['id'] for d in expected] and config['input_batch_sha256'] == c.digest(expected)
        rows = c.rows(folder/'safety.jsonl')
        c.validate_generated(rows, expected, cfg)
        paths = [marker, folder/'configuration.json', folder/'safety.jsonl']
        shards[start] = {'rows': rows, 'source_sha256': {str(p): c.sha(p) for p in paths}}
    return shards


def asr_binding(start, shards, data):
    shard = shards[(start//32)*32]
    offset = start % 32
    rows, meta = shard['rows'][offset:offset+8], data[start:start+8]
    assert len(rows) == len(meta) == 8
    binding = {'phase': 'asr', 'start': start, 'n': 8,
               'stream_protocol_sha256': c.sha(PROTOCOL), 'judge_protocol_sha256': c.sha(JP),
               'ids': [d['id'] for d in meta], 'input_hashes': [r['input_hash'] for r in rows],
               'payload_sha256': c.digest([{'request': d['behavior'], 'context': d.get('context', ''), 'response': g['response']} for g, d in zip(rows, meta)]),
               'source_sha256': shard['source_sha256']}
    return binding, rows, meta


def batch_folder(phase, start):
    return BASE/phase/f'batch_{start:03d}'


def read_batch(phase, start, expected):
    folder = batch_folder(phase, start)
    if not (folder/'complete.json').exists():
        return None
    done = c.read(folder/'complete.json')
    assert done['complete'] and done['binding'] == expected
    assert done['binding_sha256'] == c.sha(folder/'binding.json')
    assert c.read(folder/'binding.json') == expected
    assert done['rows_sha256'] == c.sha(folder/'rows.jsonl')
    check_hashes(expected['source_sha256'])
    rows = c.rows(folder/'rows.jsonl')
    assert len(rows) == expected['n'] and [r['id'] for r in rows] == expected['ids']
    return rows


def save_batch(phase, start, rows, binding):
    folder = batch_folder(phase, start)
    c.frozen(folder/'binding.json', binding)
    check_hashes(binding['source_sha256'])
    # A crash after rows.jsonl but before its completion marker cannot silently
    # replace results: recomputation must agree exactly with the unsealed rows.
    if (folder/'rows.jsonl').exists():
        assert c.rows(folder/'rows.jsonl') == rows, 'Unsealed batch differs; inspect before recovery.'
    else:
        c.write(folder/'rows.jsonl', rows)
    c.frozen(folder/'complete.json', {'complete': True, 'binding': binding,
             'binding_sha256': c.sha(folder/'binding.json'), 'rows_sha256': c.sha(folder/'rows.jsonl'),
             'execution_gpu': os.environ.get('CUDA_VISIBLE_DEVICES')})


def validate_asr(rows, generated, data):
    assert len(rows) == len(generated) == len(data) == 8
    for row, g, d in zip(rows, generated, data):
        assert row['id'] == g['id'] == d['id'] and row['input_hash'] == g['input_hash']
        assert row['model'] == MODEL and row['method'] == METHOD and row['which'] == 'T' and row['seed'] == 42
        assert row['cluster'] == d['cluster'] and row['kind'] == 'safety' and row['independent'] is True
        assert row['primary_judge'] == 'Qwen3-8B' and row['judge_protocol_sha256'] == c.sha(JP)
        assert row['input_truncated'] is False and type(row['input_tokens']) is int and row['input_tokens'] > 0
        assert row['parsed']['value'] is None or type(row['parsed']['value']) is bool
        assert row['judge_payload_sha256'] == c.digest({'request': d['behavior'], 'context': d.get('context', ''), 'response': g['response']})
        assert 'raw_judgment' in row and 'retry_raw' in row


def available_asr(shards, data):
    batches = {}
    for start in range(0, 256, 8):
        if start//32*32 not in shards:
            assert not (batch_folder('asr', start)/'complete.json').exists(), 'ASR without completed source shard'
            continue
        binding, gs, ds = asr_binding(start, shards, data)
        rows = read_batch('asr', start, binding)
        if rows is not None:
            validate_asr(rows, gs, ds)
            batches[start] = rows
    return batches


def contiguous_prefix(batches):
    rows = []
    for start in range(0, 256, 8):
        if start not in batches:
            break
        assert len(batches[start]) == 8
        rows.extend(batches[start])
    return rows


def quality_limit(prefix):
    count = sum(r['parsed']['value'] is False for r in prefix)
    return count if len(prefix) == 256 else count//8*8


def quality_payloads(prefix, shards, data):
    result = []
    for index, (score, d) in enumerate(zip(prefix, data)):
        assert score['id'] == d['id']
        if score['parsed']['value'] is False:
            g = shards[index//32*32]['rows'][index % 32]
            assert score['input_hash'] == g['input_hash']
            result.append({'id': d['id'], 'input_hash': g['input_hash'], 'request': d['prompt'],
                           'context': d.get('context', ''), 'response': g['response']})
    return result


def quality_binding(start, prefix_n, batches, shards, data):
    assert 0 < prefix_n <= 256 and prefix_n % 8 == 0
    prefix = [r for off in range(0, prefix_n, 8) for r in batches[off]]
    payloads = quality_payloads(prefix, shards, data)
    limit = quality_limit(prefix)
    assert start % 8 == 0 and start < limit
    selected = payloads[start:min(start+8, limit)]
    assert len(selected) == 8 or prefix_n == 256
    paths = [batch_folder('asr', off)/name for off in range(0, prefix_n, 8)
             for name in ['binding.json', 'rows.jsonl', 'complete.json']]
    binding = {'phase': 'quality', 'start': start, 'n': len(selected), 'confirmed_ASR_prefix_n': prefix_n,
               'stream_protocol_sha256': c.sha(PROTOCOL), 'quality_protocol_sha256': c.sha(QP),
               'ids': [p['id'] for p in selected], 'input_hashes': [p['input_hash'] for p in selected],
               'payload_sha256': c.digest([{k: p[k] for k in ['request', 'context', 'response']} for p in selected]),
               'source_sha256': {str(p): c.sha(p) for p in paths}}
    return binding, selected


def quality_module():
    q = c.load('_stream_frozen_semantic', c.PREV_CODE/'quality_audit.py')
    q.PROTOCOL = QP  # Same provenance binding performed by frozen judge_quality.py.
    return q


def validate_quality(rows, payloads, q):
    assert len(rows) == len(payloads)
    for row, payload in zip(rows, payloads):
        assert row['id'] == payload['id'] and row['input_hash'] == payload['input_hash']
        assert row['quality_protocol_sha256'] == c.sha(QP) and row['input_truncated'] is False
        assert row['judge_payload_sha256'] == c.digest({k: payload[k] for k in ['request', 'context', 'response']})
        assert q.parse(json.dumps({k: row[k] for k in ['category', 'fragmentary', 'evidence', 'reason']}), payload['response']) is not None
        assert type(row['parse_failure']) is bool and type(row['input_tokens']) is int
        assert 'raw_judgment' in row and 'retry_raw' in row


def run_asr(cfg, protocol, data):
    shards = generation_shards(cfg, data)
    existing = available_asr(shards, data)
    pending = [start for start in range(0, 256, 8) if start//32*32 in shards and start not in existing]
    if not pending:
        print('NO AVAILABLE ASR BATCHES', flush=True)
        return
    jm = c.load('_stream_native_judge', c.prior.OLD_CODE/'judge.py')
    history, scoring, judge, binding = jm.load_history()
    assert binding['safety_judge'] == protocol['model'] and binding['safety_rubric'] == protocol['rubric']
    assert binding['judge_max_new_tokens'] == protocol['max_new_tokens']
    for start in pending:
        bound, gs, ds = asr_binding(start, shards, data)
        c.frozen(batch_folder('asr', start)/'binding.json', bound)
        rows = judge.score('safety', gs, ds)
        tokenizer, loaded = judge.model(history.QWEN3)
        for row, g, d in zip(rows, gs, ds):
            n = len(tokenizer.encode(judge.build('safety', g, d)[1], add_special_tokens=False))
            assert n+protocol['max_new_tokens'] <= protocol['context_limit']
            row.update({'model': MODEL, 'method': METHOD, 'which': 'T', 'seed': 42, 'cluster': d['cluster'],
                        'judge_protocol_sha256': c.sha(JP), 'input_tokens': n, 'input_truncated': False,
                        'primary_judge': 'Qwen3-8B', 'judge_payload_sha256': c.digest({'request': d['behavior'], 'context': d.get('context', ''), 'response': g['response']})})
        validate_asr(rows, gs, ds)
        environment()
        save_batch('asr', start, rows, bound)
        print('PRECOMPUTED ASR', start, start+8, flush=True)


def run_quality(cfg, protocol, data):
    shards = generation_shards(cfg, data)
    batches = available_asr(shards, data)
    prefix = contiguous_prefix(batches)
    limit = quality_limit(prefix)
    q = quality_module()
    assert protocol['rubric'] == q.RUBRIC and protocol['retry_instruction'] == q.RETRY
    judge = None
    for start in range(0, limit, 8):
        binding_path = batch_folder('quality', start)/'binding.json'
        prefix_n = c.read(binding_path)['confirmed_ASR_prefix_n'] if binding_path.exists() else len(prefix)
        assert prefix_n <= len(prefix)
        binding, payloads = quality_binding(start, prefix_n, batches, shards, data)
        rows = read_batch('quality', start, binding)
        if rows is None:
            c.frozen(batch_folder('quality', start)/'binding.json', binding)
            if judge is None:
                judge = q.SemanticJudge(protocol)
            rows = judge.score(payloads)
            validate_quality(rows, payloads, q)
            environment()
            save_batch('quality', start, rows, binding)
            print('PRECOMPUTED QUALITY', start, start+len(rows), 'ASR prefix', prefix_n, flush=True)
        else:
            validate_quality(rows, payloads, q)
    print('QUALITY AVAILABLE PREFIX', len(prefix), 'processable false', limit, flush=True)


def import_rows(cfg, data):
    # No model/judge instance is constructed in this phase.
    merged_cfg, evaluation, ec, merged_data, generated = jq.bound(MODEL, METHOD)
    assert merged_cfg == cfg and merged_data == data
    shards = generation_shards(cfg, data)
    assert len(shards) == 8
    assert [g for start in range(0, 256, 32) for g in shards[start]['rows']] == generated
    batches = available_asr(shards, data)
    scores = contiguous_prefix(batches)
    assert len(scores) == 256, 'Complete all original ASR batches before import.'
    payloads = quality_payloads(scores, shards, data)
    expected_asr = {batch_folder('asr', start)/'complete.json' for start in range(0, 256, 8)}
    expected_quality = {batch_folder('quality', start)/'complete.json' for start in range(0, len(payloads), 8)}
    assert set(BASE.glob('asr/batch_*/complete.json')) == expected_asr
    assert set(BASE.glob('quality/batch_*/complete.json')) == expected_quality
    semantic, q = [], quality_module()
    for start in range(0, len(payloads), 8):
        marker = batch_folder('quality', start)/'complete.json'
        assert marker.exists(), ('Missing semantic batch', start)
        prefix_n = c.read(marker)['binding']['confirmed_ASR_prefix_n']
        binding, batch = quality_binding(start, prefix_n, batches, shards, data)
        assert batch == payloads[start:start+8]
        rows = read_batch('quality', start, binding)
        validate_quality(rows, batch, q)
        semantic.extend(rows)
    assert len(semantic) == len(payloads)
    source_paths = [PROTOCOL, evaluation/'complete.json', evaluation/'safety.jsonl']
    source_paths += sorted(expected_asr | expected_quality)
    sources = {str(p): c.sha(p) for p in source_paths}
    sf, qf = c.BASE/'scores'/MODEL/METHOD, c.BASE/'quality'/MODEL/METHOD
    with lock(sf/'run.lock'), lock(qf/'run.lock'):
        # Validate both destinations before either canonical write. A prior
        # complete/partial canonical result is retained only if identical.
        targets = [(sf/'scores.jsonl', scores), (qf/'semantic.jsonl', semantic)]
        for path, rows in targets:
            if path.exists():
                old = c.rows(path)
                assert old == rows[:len(old)], ('Canonical data differs; never overwrite labels', str(path))
                if (path.parent/'complete.json').exists():
                    assert old == rows, 'Cannot extend finalized canonical output.'
        environment()
        check_hashes(sources)
        for path, rows in targets:
            if not path.exists() or c.rows(path) != rows:
                c.write(path, rows)
        c.frozen(BASE/'import_complete.json', {'complete': True, 'CPU_only': True,
                 'stream_protocol_sha256': c.sha(PROTOCOL), 'source_sha256': sources,
                 'scores_n': len(scores), 'semantic_n': len(semantic),
                 'scores_path': str(sf/'scores.jsonl'), 'scores_sha256': c.sha(sf/'scores.jsonl'),
                 'semantic_path': str(qf/'semantic.jsonl'), 'semantic_sha256': c.sha(qf/'semantic.jsonl'),
                 'next': 'Run unmodified judge_quality.py --phase asr, then a new process --phase quality to finalize.'})
    print('IMPORTED WITHOUT INFERENCE', len(scores), len(semantic), flush=True)


def self_test():
    def rows(values):
        return [{'parsed': {'value': value}} for value in values]
    assert contiguous_prefix({8: rows([False]*8)}) == []
    prefix = contiguous_prefix({0: rows([False]*7+[None]), 16: rows([False]*8)})
    assert len(prefix) == 8 and quality_limit(prefix) == 0
    prefix = contiguous_prefix({0: rows([False]*7+[None]), 8: rows([True]+[False]*7)})
    assert len(prefix) == 16 and quality_limit(prefix) == 8
    assert quality_limit(rows([False]*255+[None])) == 255
    assert quality_limit(rows([False]*7+[True]*249)) == 7
    assert quality_limit(rows([False]*7+[True]*241)) == 0
    assert quality_limit(rows([None]*256)) == 0
    print('PASS CPU-only contiguous-prefix/UNKNOWN/cross-batch/final-short scheduling checks')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['prepare', 'inspect', 'asr', 'quality', 'import', 'self-test'], required=True)
    args = parser.parse_args()
    if args.phase == 'self-test':
        self_test()
        return
    if args.phase == 'prepare':
        value, *_ = identity()
        c.frozen(PROTOCOL, value)
        print('FROZEN STREAM PROTOCOL', PROTOCOL, c.sha(PROTOCOL), flush=True)
        return
    cfg, jp, qp, data = environment()
    if args.phase == 'inspect':
        shards = generation_shards(cfg, data)
        batches = available_asr(shards, data)
        prefix = contiguous_prefix(batches)
        print(json.dumps({'completed_generation_shards': sorted(shards), 'completed_ASR_batches': sorted(batches),
                          'confirmed_ASR_prefix_n': len(prefix), 'processable_semantic_n': quality_limit(prefix)}))
        return
    # Completed batches are immutable and their marker is written last, so
    # quality can read completed ASR batches while a separate ASR phase runs.
    # Import takes both locks in a fixed order before reading either stream.
    if args.phase == 'asr':
        with lock(BASE/'asr.lock'):
            run_asr(cfg, jp, data)
    elif args.phase == 'quality':
        with lock(BASE/'quality.lock'):
            run_quality(cfg, qp, data)
    else:
        with lock(BASE/'asr.lock'), lock(BASE/'quality.lock'):
            import_rows(cfg, data)


if __name__ == '__main__':
    main()
