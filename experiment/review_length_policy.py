"""Independent validation of the user's authorized long-input deferral scope."""
from pathlib import Path
import hashlib, json

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def load_length_policy(base):
    path = base / 'length_defer_policy.json'
    if not path.exists():
        return None, {}
    policy = json.loads(path.read_text())
    digest = sha(path)
    lock = json.loads((base / 'length_defer_policy_lock.json').read_text())
    assert lock['sha256'] == digest and Path(lock['path']).resolve() == path.resolve(), 'Long-input policy lock mismatch'
    assert policy['threshold_judge_tokens'] == 4096, 'Unexpected length threshold'
    assert policy['user_max_fraction'] == .1, 'User authorized at most10%'
    assert set(policy['row_files']) == {'gemma3_4b', 'llama31_8b', 'gemma3_12b'}
    assert policy['comparison'] == 'strictly_greater_than' and policy['fixed_denominator'] is True
    assert policy['deferred_are_judge_unknown'] is False and policy['deferred_may_enter_cache'] is False
    assert policy['base_judge_runtime_revision_sha256'] == sha(base / 'judge_runtime_revision.json')
    assert policy['original_test_lock_sha256'] == sha(base / 'test_lock.json')
    assert policy['batch_by_model'] == {'gemma3_4b': 32, 'llama31_8b': 64, 'gemma3_12b': 64}
    binding_ref = policy['source_binding']
    assert binding_ref['n_files'] == 600 and sha(binding_ref['path']) == binding_ref['sha256']
    binding = json.loads(Path(binding_ref['path']).read_text())
    assert binding['n_files'] == len(binding['files']) == 600
    source_keys = set()
    for entry in binding['files']:
        key = (entry['model'], entry['split'], entry['control_id'])
        assert key not in source_keys
        source_keys.add(key)
        expected = base / entry['model'] / 'evaluations' / entry['split'] / entry['control_id'] / 'safety.jsonl'
        assert Path(entry['path']).resolve() == expected.resolve()
        assert expected.stat().st_size == entry['bytes'] and sha(expected) == entry['sha256'], 'Generated text changed after length census'

    for source, expected in policy.get('source_code_hashes', {}).items():
        assert sha(source) == expected, 'Deferred scorer source changed: ' + source
    longs, total, per_model = {}, 0, {}
    for model, source in policy['row_files'].items():
        rowfile = Path(source['path'])
        assert sha(rowfile) == source['sha256'], 'Length census changed: ' + str(rowfile)
        seen, long_count = set(), 0
        for line in rowfile.open():
            row = json.loads(line)
            key = (model, row['split'], row['control_id'], row['index'])
            assert key not in seen, 'Duplicate length census row'
            seen.add(key)
            if row['judge_tokens'] > 4096:
                longs[key] = (row['id'], row['judge_tokens'])
                long_count += 1
        assert len(seen) == 132900, 'Length census must cover all original safety rows'
        total += len(seen)
        per_model[model] = {'rows': len(seen), 'eligible_long_rows': long_count}
    assert total == 398700 and len(longs) == 6445 and len(longs) / total <= .1
    return {'path': str(path), 'sha256': digest, 'threshold_judge_tokens': 4096, 'user_max_fraction': .1, 'eligible_long_rows': len(longs), 'total_original_rows': total, 'per_model': per_model}, longs
