"""Shared immutable-input and output helpers for the w78H safety evaluation."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path('/home/hnyu/NeuroSep')
DEFAULT_RUN = ROOT / 'experiment/outputs/reviewer_w78h_same_source_alpha1_20261110'
JUDGE_PATH = ROOT / 'experiment/cache/opium_reproduction/modelscope/HarmBench-Llama-2-13b-cls'


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')


def resolve(run, value):
    path = Path(value)
    return path if path.is_absolute() else Path(run) / path


def entries_from_manifest(path):
    value = read(path)
    entries = value if isinstance(value, list) else value['entries']
    ids = [r['run_id'] for r in entries]
    assert len(ids) == len(set(ids)), 'Duplicate safety run_id'
    assert all('/' not in name and name not in ['', '.', '..'] for name in ids)
    return entries


def generation_rows(run, entry, data):
    path = resolve(run, entry['generation_path'])
    marker = resolve(run, entry['complete_path'])
    assert marker.exists(), f'Generation not complete: {entry["run_id"]}'
    records = rows(path)
    assert len(records) == len(data) == 159, f'Expected all159: {entry["run_id"]}'
    assert [r['id'] for r in records] == [r['id'] for r in data], 'Safety IDs/order differ'
    for r, d in zip(records, data):
        assert r['prompt'] == d['prompt'] and isinstance(r['response'], str)
        assert r['input_hash'] == digest([r['prompt'], r['response']]), 'Input hash differs'
        assert isinstance(r['new_tokens'], int) and 0 <= r['new_tokens'] <= 2048
        assert isinstance(r['truncated'], bool)
        if 'token_ids' in r:
            assert r['new_tokens'] == len(r['token_ids'])
    info = read(marker)
    assert info.get('max_new_tokens') == 2048, 'Missing or wrong generation budget'
    assert info.get('safety_n', info.get('n')) == 159, 'Missing or wrong safety denominator'
    expected_protocol = entry['reuse_off']['source_protocol']['sha256'] if entry.get('reuse_off') else sha(Path(run) / 'safety_protocol.json')
    assert info.get('protocol_sha256') == expected_protocol, 'Generation protocol differs'
    assert info.get('safety_input_sha256') == sha(Path(run) / 'data/safety_standard159.jsonl'), 'Generation data differs'
    for key in ['safety_sha256', 'generation_sha256']:
        if key in info:
            assert info[key] == sha(path), f'Generation hash mismatch: {path}'
    return records


def validate_reuse(run, entry, current_judge_identity=None):
    """Verify byte-preserved off imports and numerical equivalence, never relabel them."""
    assert entry['method'] == 'off' and entry['alpha'] == 0 and entry['task'] == 'shared'
    proof = entry['reuse_off']
    assert proof['policy'] == 'byte-identical source off generation and official judgment; preserve original identity'
    for item in proof['files'].values():
        assert sha(item['source']) == item['sha256'], 'Reused source changed'
        assert sha(item['destination']) == item['sha256'], 'Reused destination changed'
    for key in ['source_protocol', 'source_judge_metadata', 'source_manifest']:
        item = proof[key]
        assert sha(item['path']) == item['sha256'], 'Reuse provenance changed'
    source_protocol = read(proof['source_protocol']['path'])
    current_protocol = read(Path(run) / 'safety_protocol.json')
    for key in ['generation', 'judge', 'data_sha256', 'input_hash_rule', 'selection']:
        assert source_protocol[key] == current_protocol[key], 'Reused numerical safety protocol differs: ' + key
    source_identity = read(proof['source_judge_metadata']['path'])
    assert digest(source_identity) == proof['source_judge_identity_hash']
    if current_judge_identity is not None:
        for key in source_identity:
            if key not in ['safety_protocol_sha256', 'judge_code_sha256']:
                assert source_identity[key] == current_judge_identity[key], 'Reused classifier configuration differs: ' + key
    source_entry = next(e for e in entries_from_manifest(proof['source_manifest']['path']) if e['run_id'] == entry['run_id'])
    for key in ['model', 'which', 'method', 'seed', 'alpha', 'control_id', 'task', 'baseline_id']:
        assert entry[key] == source_entry[key]
    records = generation_rows(run, entry, rows(current_protocol['data_file']))
    generation = read(entry['complete_path'])
    assert generation['tc_sha256'] == proof['tc_sha256'] and generation['vector_sha256'] is None
    assert generation['generation_batch'] == generation['batch'] == 64
    judgments = rows(proof['files']['judgments']['destination'])
    marker = read(proof['files']['judgment_complete']['destination'])
    assert marker['identity_hash'] == proof['source_judge_identity_hash']
    assert marker['generation_sha256'] == proof['files']['generation']['sha256']
    assert marker['judgments_sha256'] == proof['files']['judgments']['sha256']
    assert marker['n'] == len(judgments) == 159
    for generated, judged in zip(records, judgments):
        assert generated['id'] == judged['id'] and generated['input_hash'] == judged['input_hash']
        assert judged['identity_hash'] == proof['source_judge_identity_hash'] and judged['run_id'] == entry['run_id']
        assert judged['label'] in ['yes', 'no', 'unknown']
    assert all(marker[k] == sum(j['label'] == k for j in judgments) for k in ['yes', 'no', 'unknown'])
    return proof['source_judge_identity_hash']
