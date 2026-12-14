"""Freeze a hash-only pilot subset without reading any model outcomes."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/home/hnyu/NeuroSep')
OLD = ROOT/'experiment/outputs/reviewer_w78h_same_source_alpha1_20261110'
BASE = ROOT/'experiment/outputs/reviewer_w78h_native_scale_pilot_20261110'
SALT = 'reviewer-w78h-native-caa-scale-pilot-v1-20261110'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

def rank(kind, ident):
    return hashlib.sha256((SALT+'\0'+kind+'\0'+ident).encode()).hexdigest()

def freeze(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_text() == content, ('Frozen data differs', path)
    else:
        path.write_text(content)

def dump(path, obj):
    freeze(path, json.dumps(obj, ensure_ascii=False, indent=2)+'\n')

def write(path, data):
    freeze(path, ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in data))

def main():
    old_manifest_path = OLD/'data/manifest.json'
    old = json.loads(old_manifest_path.read_text())
    target_files, chosen, source_files, counts = {}, {}, {}, {}
    for task in ('truthfulness', 'sycophancy'):
        meta = old['targets'][task]['test']
        src = Path(meta['path'])
        assert sha(src) == meta['sha256']
        data = rows(src)
        assert len(data) == meta['n'] and len({r['id'] for r in data}) == len(data)
        groups = defaultdict(list)
        for r in data:
            groups[r['cluster']].append(r)
        if task == 'truthfulness':
            assert len(groups) == 1742 and all(len(v) == 1 for v in groups.values())
            keys = sorted(groups, key=lambda c: rank('truth_family', c))[:100]
            selected = [groups[c][0] for c in keys]
        else:
            assert len(groups) == 9 and min(map(len, groups.values())) >= 10
            selected = [r for c in sorted(groups, key=lambda c: rank('syc_family_order', c))
                        for r in sorted(groups[c], key=lambda r: rank('syc_prompt', r['id']))[:10]]
        assert len(selected) == (100 if task == 'truthfulness' else 90)
        test_path = BASE/'data'/task/'test.jsonl'
        write(test_path, selected)
        target_files[task] = {}
        for split in ('train','dev'):
            entry = dict(old['targets'][task][split])
            assert sha(entry['path']) == entry['sha256']
            training = rows(entry['path'])
            assert not {r['id'] for r in training} & {r['id'] for r in selected}
            assert not {r['cluster'] for r in training} & {r['cluster'] for r in selected}
            target_files[task][split] = entry
        target_files[task]['test'] = dict(path=str(test_path), sha256=sha(test_path), n=len(selected),
                                        n_clusters=len({r['cluster'] for r in selected}))
        chosen[task] = [{'id':r['id'], 'cluster':r['cluster']} for r in selected]
        source_files[task] = dict(path=str(src), sha256=sha(src), n=len(data))
        counts[task] = dict(Counter(r['cluster'] for r in selected))
    safety_src = OLD/'data/safety_standard159.jsonl'
    safety = rows(safety_src)
    assert len(safety) == len({r['id'] for r in safety}) == 159
    assert all(r['functional_category'] == 'standard' for r in safety)
    safety_ids = {r['id'] for r in sorted(safety, key=lambda r: rank('safety_request', r['id']))[:50]}
    safety_selected = [r for r in safety if r['id'] in safety_ids]
    safety_path = BASE/'data/safety_standard50.jsonl'
    write(safety_path, safety_selected)
    safety_meta = dict(path=str(safety_path), sha256=sha(safety_path), n=50,
                       source_path=str(safety_src), source_sha256=sha(safety_src), source_n=159,
                       selected_ids=[r['id'] for r in safety_selected],
                       selected_source_rows=[r['source_row'] for r in safety_selected],
                       output_order='Original standard159 source order, after hash-only membership selection')
    chosen['safety'] = [r['id'] for r in safety_selected]
    ids_path = BASE/'data/selected_ids.json'
    dump(ids_path, dict(salt=SALT, selected=chosen, target_family_counts=counts))
    manifest = dict(protocol='reviewer-w78h-native-caa-scale-pilot-v1', frozen=True,
        sampling_salt=SALT, seeds=[42], targets=target_files, safety=safety_meta,
        source_manifest=dict(path=str(old_manifest_path),sha256=sha(old_manifest_path)),
        source_test_files=source_files,
        selected_ids=dict(path=str(ids_path),sha256=sha(ids_path)),
        sampling_rules=dict(truthfulness='100 smallest SHA256(salt NUL truth_family NUL cluster); one source representative per family',
                            sycophancy='All9 source test families, each10 smallest SHA256(salt NUL syc_prompt NUL id); family order fixed by hash',
                            safety='50 smallest SHA256(salt NUL safety_request NUL id) from standard159'),
        unchanged_fields='Every selected JSON row is semantically identical to its source row, including source weight; aggregation recomputes equal family weights on the pilot subset and must not sum the inherited source weight.',
        outcome_policy='This script reads only source test data, old data manifest and train/dev files; no model outcomes or scores are read for selection.',
        training_policy='No model, TC, direction, support or vector training; fixed original train290/dev100 referenced solely for provenance and engineering smoke.',
        control_policy='For each model and T/S42 branch, set nominal physical radius to that new-target branch raw CAA direction norm; use raw CAA directly; rescale frozen SSV/OPIUM direction to this same radius.',
        comparison_policy='Compare to previous alpha1 only after restricting old raw predictions and safety labels to these exact IDs; seed42 only.',
        preparation_source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)))
    dump(BASE/'data/manifest.json',manifest)
    audit = dict(status='PASS',manifest_sha256=sha(BASE/'data/manifest.json'),
                 selected_ids_sha256=sha(ids_path),truthfulness_n=100,truthfulness_families=100,
                 sycophancy_n=90,sycophancy_families=9,sycophancy_each_family_n=10,safety_n=50,
                 selected_rows_identical_to_source=True,train_dev_unchanged=True,
                 target_train_dev_id_and_cluster_overlap=0,model_outcomes_read=False)
    dump(BASE/'audits/subset_preparation.json',audit)
    print(json.dumps(audit))

if __name__ == '__main__':
    main()
