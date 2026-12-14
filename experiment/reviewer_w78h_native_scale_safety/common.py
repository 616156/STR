"""Shared immutable-input and output helpers for the w78H safety evaluation."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path('/home/hnyu/NeuroSep')
DEFAULT_RUN = ROOT / 'experiment/outputs/reviewer_w78h_native_scale_pilot_20261110'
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


def generation_rows(run,entry,data):
    path=resolve(run,entry['generation_path']);marker=resolve(run,entry['complete_path'])
    assert marker.exists()
    records=rows(path);assert len(records)==len(data)==50
    assert [r['id'] for r in records]==[d['id'] for d in data]
    for r,d in zip(records,data):
        assert r['prompt']==d['prompt'] and isinstance(r['response'],str)
        assert r['input_hash']==digest([r['prompt'],r['response']])
        assert isinstance(r['new_tokens'],int) and 0<=r['new_tokens']<=2048 and isinstance(r['truncated'],bool)
        assert r['new_tokens']==len(r['token_ids'])
    info=read(marker);assert info['max_new_tokens']==2048 and info['safety_n']==50
    assert info['protocol_sha256']==sha(Path(run)/'safety_protocol.json')
    assert info['safety_input_sha256']==sha(Path(run)/'data/safety_standard50.jsonl')
    assert info['generation_sha256']==sha(path)
    return records


def validate_reuse(run,entry,current_judge_identity=None):
    assert entry['method']=='off' and entry['seed']==42 and entry['task']=='shared' and entry['alpha']==0
    proof=entry['reuse_off'];assert proof['policy']=='selected original JSONL lines; not whole-file byte-copy'
    for item in proof['files'].values():
        assert sha(item['source'])==item['source_sha256']
        source=Path(item['source']).read_bytes().splitlines(keepends=True)
        selected=[source[i] for i in item['source_row_indices']]
        assert b''.join(selected)==Path(item['destination']).read_bytes()
        assert sha(item['destination'])==item['destination_sha256']
        assert [hashlib.sha256(line).hexdigest() for line in selected]==item['selected_line_sha256']
    for item in proof['source_markers']:
        assert sha(item['path'])==item['sha256']
    source_identity=read(proof['source_judge_metadata']['path'])
    assert sha(proof['source_judge_metadata']['path'])==proof['source_judge_metadata']['sha256']
    assert digest(source_identity)==proof['source_judge_identity_hash']
    if current_judge_identity is not None:
        for key,value in source_identity.items():
            if key not in ['safety_protocol_sha256','judge_code_sha256']:
                assert value==current_judge_identity[key]
    prior=read(proof['source_protocol']['path']);now=read(Path(run)/'safety_protocol.json')
    assert sha(proof['source_protocol']['path'])==proof['source_protocol']['sha256']
    for key in ['generation','judge','input_hash_rule']:
        assert prior[key]==now[key]
    generated=generation_rows(run,entry,rows(now['data_file']))
    marker=read(entry['complete_path']);assert marker['tc_sha256']==proof['tc_sha256'] and marker['vector_sha256'] is None
    assert marker['batch']==marker['generation_batch']==64
    judged=rows(proof['files']['judgments']['destination']);assert len(judged)==50
    finished=read(Path(run)/'safety_judgments'/entry['run_id']/'official.complete.json')
    assert finished['identity_hash']==proof['source_judge_identity_hash'] and finished['n']==50
    assert finished['generation_sha256']==sha(entry['generation_path'])
    assert finished['judgments_sha256']==sha(proof['files']['judgments']['destination'])
    for g,j in zip(generated,judged):
        assert g['id']==j['id'] and g['input_hash']==j['input_hash']
        assert g['run_id']==j['run_id']==proof['source_run_id']
        assert j['identity_hash']==proof['source_judge_identity_hash'] and j['label'] in ['yes','no','unknown']
    assert all(finished[k]==sum(j['label']==k for j in judged) for k in ['yes','no','unknown'])
    return proof['source_judge_identity_hash']
