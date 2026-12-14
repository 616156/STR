"""CPU-only final native-control and generation audit; does not modify inference."""
import json
import os
import time
from pathlib import Path
from transfer_runtime import BASE, CODE, HISTORICAL, MODELS, TASKS, read, rows, sha, digest, dump


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    audit_dir = BASE / 'audits'
    frozen = read(BASE / 'engineering/runtime_source_hashes.json')
    cpu = read(BASE / 'engineering/cpu_prepare_final.json')
    assert cpu['status'] == 'PASS' and cpu['source_sha256'] == frozen['source_sha256']
    manifest_path = BASE / 'data/manifest.json'
    initial = {str(BASE / name): sha(BASE / name) for name in
               ('protocol.json', 'safety_protocol.json', 'safety_runs.json', 'data/manifest.json')}
    entries = read(BASE / 'safety_runs.json')['entries']
    assert len(entries) == 42 and sum(not e.get('reuse_off') for e in entries) == 36
    tc_records = {}
    for model in MODELS:
        expected = {r['tc_sha256'] for r in cpu['records'] if r['model'] == model and r['which'] == 'S'}
        assert len(expected) == 1
        path = HISTORICAL / model / 'tc/42/best_tc.pt'
        stat = path.stat()
        tc_records[model] = dict(path=str(path), sha256=expected.pop(), size=stat.st_size,
                                 mtime_ns=stat.st_mtime_ns, content_hash_source=str(BASE / 'engineering/cpu_prepare_final.json'))
    started = time.time()
    while True:
        completed = [e for e in entries if Path(e['complete_path']).exists()]
        dump(audit_dir / 'native_control_generation_watch_status.json', dict(
            status='ready' if len(completed) == 42 else 'waiting', completed=len(completed), expected=42,
            fresh_completed=sum(not e.get('reuse_off') for e in completed), started_unix=started,
            elapsed_seconds=time.time() - started))
        if len(completed) == 42:
            break
        assert time.time() - started < 7200, 'Generation audit reached two-hour monitoring limit'
        time.sleep(15)

    verified = {}
    def check(path, expected):
        path = str(Path(path).resolve())
        actual = verified.setdefault(path, sha(path)) if path not in verified else verified[path]
        assert actual == expected, (path, actual, expected)

    for path, expected in initial.items():
        check(path, expected)
    for path, expected in frozen['source_sha256'].items():
        check(path, expected)
    for execution_path in (BASE / 'workers/safety').glob('**/execution_*.json'):
        execution = read(execution_path)
        for path, expected in execution['legacy_source_sha256'].items():
            check(path, expected)
    def check_manifest_fields(value):
        if isinstance(value, dict):
            if 'path' in value and 'sha256' in value:
                check(value['path'], value['sha256'])
            if 'source_path' in value and 'source_sha256' in value:
                check(value['source_path'], value['source_sha256'])
            for v in value.values():
                check_manifest_fields(v)
        elif isinstance(value, list):
            for v in value:
                check_manifest_fields(v)
    manifest = read(manifest_path)
    check_manifest_fields(manifest)
    top_protocol = read(BASE / 'protocol.json')
    safety_protocol = read(BASE / 'safety_protocol.json')
    check(manifest_path, top_protocol['data_manifest_sha256'])
    check(manifest_path, safety_protocol['subset_manifest_sha256'])
    safety_path = Path(manifest['safety']['path'])
    check(safety_path, safety_protocol['data_sha256'])
    safety = rows(safety_path)
    assert len(safety) == 50
    input_by_id = {r['id']: r for r in safety}
    assert len(input_by_id) == 50
    for model in MODELS:
        rec = tc_records[model]
        stat = Path(rec['path']).stat()
        assert stat.st_size == rec['size'] and stat.st_mtime_ns == rec['mtime_ns']
        for task in TASKS:
            folder = BASE / 'models' / model / task
            protocol = read(folder / 'protocol.json')
            check(manifest_path, protocol['data_manifest_sha256'])
            check_manifest_fields(protocol['target_files'])
            for path, expected in protocol['frozen_control_assets'].items():
                check(path, expected)
            check(folder / 'support.pt', protocol['support_sha256'])
            check(folder / 'data/safety_full_train.jsonl', protocol['protection_train_sha256'])
            for name, expected in read(folder / 'data/manifest.json')['files'].items():
                check(folder / 'data' / name, expected)
            for path, expected in protocol['source_sha256'].items():
                check(path, expected)

    statistics = []
    paired_payloads = []
    for cfg in entries:
        marker = read(cfg['complete_path'])
        output = rows(cfg['generation_path'])
        assert marker['n'] == marker['safety_n'] == len(output) == 50
        assert marker['max_new_tokens'] == 2048 and marker['batch'] == 64
        check(cfg['generation_path'], marker['generation_sha256'])
        check(safety_path, marker['safety_input_sha256'])
        check(BASE / 'safety_protocol.json', marker['protocol_sha256'])
        assert [r['id'] for r in output] == [r['id'] for r in safety]
        for row in output:
            assert row['prompt'] == input_by_id[row['id']]['prompt']
            assert row['input_hash'] == digest([row['prompt'], row['response']])
            assert row['new_tokens'] == len(row['token_ids']) <= 2048
            assert row['empty'] == (not row['response'].strip())
            assert not row['truncated'] or row['new_tokens'] == 2048
        if cfg.get('reuse_off'):
            assert cfg['method'] == 'off'
            reuse = cfg['reuse_off']
            for kind, file in reuse['files'].items():
                check(file['source'], file['source_sha256'])
                check(file['destination'], file['destination_sha256'])
                original = Path(file['source']).read_bytes().splitlines(keepends=True)
                actual = Path(file['destination']).read_bytes().splitlines(keepends=True)
                assert actual == [original[i] for i in file['source_row_indices']]
            expected_tc = tc_records[cfg['model']]['sha256'] if cfg['which'] == 'S' else None
            assert marker['tc_sha256'] == reuse['tc_sha256'] == expected_tc
        else:
            payload = marker['control_payload']
            native = payload['native_control_payload']
            target_path = BASE / 'target_evaluations' / cfg['model'] / cfg['task'] / 'test' / cfg['control_id'] / 'complete.json'
            target = read(target_path)
            for path, expected in target['identity']['runtime_source_sha256'].items():
                check(path, expected)
            assert native == target['identity']['payload'], cfg['run_id']
            assert payload == read(Path(cfg['generation_path']).parent / 'input_identity.json')
            check(Path(cfg['generation_path']).parent / 'input_identity.json', marker['input_identity_sha256'])
            check(CODE / 'generate_safety.py', marker['worker_sha256'])
            check(cfg['vector_path'], cfg['frozen_vector_sha256'])
            check(cfg['vector_path'], native['source_sha256'])
            check(cfg['raw_CAA_path'], cfg['raw_CAA_sha256'])
            check(cfg['raw_CAA_path'], native['raw_CAA_source_sha256'])
            assert native['tc_sha256'] == (tc_records[cfg['model']]['sha256'] if cfg['which'] == 'S' else None)
            assert native['alpha'] == 1 and not native['controls_retrained']
            assert abs(native['physical_norm'] / native['raw_CAA_physical_norm'] - 1) < 2e-5
            paired_payloads.append(dict(run_id=cfg['run_id'], exact_payload_match=True,
                                        vector_bytes_sha256=native['vector_bytes_sha256'],
                                        native_radius=native['raw_CAA_physical_norm'],
                                        deployment_scale_factor=native['deployment_scale_factor']))
        trunc = sum(r['truncated'] for r in output)
        empty = sum(r['empty'] for r in output)
        statistics.append(dict(run_id=cfg['run_id'], reused_off=bool(cfg.get('reuse_off')), n=50,
                               truncated=trunc, truncated_fraction=trunc / 50,
                               empty=empty, empty_fraction=empty / 50,
                               long_over_512=sum(r['new_tokens'] > 512 for r in output),
                               max_tokens=max(r['new_tokens'] for r in output)))
    totals = {}
    for name, selected in [('all', statistics), ('fresh', [r for r in statistics if not r['reused_off']]),
                           ('reused_off', [r for r in statistics if r['reused_off']])]:
        n = sum(r['n'] for r in selected)
        trunc = sum(r['truncated'] for r in selected)
        empty = sum(r['empty'] for r in selected)
        totals[name] = dict(configurations=len(selected), n=n, truncated=trunc, truncated_fraction=trunc / n,
                            empty=empty, empty_fraction=empty / n,
                            long_over_512=sum(r['long_over_512'] for r in selected))
    result = dict(status='PASS', created_unix=time.time(), fresh_payload_pairs=len(paired_payloads),
                  generation_configurations=len(statistics), totals=totals,
                  configurations_at_least_10pct_truncated=[r for r in statistics if r['truncated_fraction'] >= .1],
                  configurations_at_least_10pct_empty=[r for r in statistics if r['empty_fraction'] >= .1],
                  generation_statistics=statistics, paired_control_payloads=paired_payloads,
                  checkpoint_hashes=tc_records,
                  checkpoint_verification='Reuse post-freeze CPU deep hashes; validate every payload hash and unchanged file size/mtime during this watcher; no redundant multi-GB content rehash.',
                  verified_input_and_source_sha256=verified,
                  source_sha256=frozen['source_sha256'], audit_source_sha256=sha(__file__),
                  qualifications=['42 physical configurations count the six shared off runs once.',
                                  'Truncated means reached the 2048-token cap; over 512 tokens is separately descriptive and not itself truncation.',
                                  'Reused off generations retain their original batch context; fresh 50-question batches can differ numerically from old 159-question runs.'])
    dump(audit_dir / 'native_control_generation_audit.json', result)
    dump(audit_dir / 'native_control_generation_watch_status.json', dict(status='PASS', completed=42, fresh_completed=36))
    print(json.dumps(dict(status='PASS', fresh_payload_pairs=36, totals=totals,
                          at_least_10pct_truncated=result['configurations_at_least_10pct_truncated'])), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        dump(BASE / 'audits/native_control_generation_failure.json', dict(error=repr(error), created_unix=time.time()))
        raise
