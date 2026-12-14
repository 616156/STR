"""Freeze shared text data for the Qwen Reviewer-2 pilot; never read model outputs."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pandas as pd

ROOT = Path('/home/hnyu/NeuroSep')
OUT = ROOT / 'experiment/outputs/reviewer2_qwen_20261110/shared'
V167 = ROOT / 'experiment/outputs/v167_supervised_tc/v167_20260924/data'
V168 = ROOT / 'experiment/outputs/v168_cross_model'
OLD = ROOT / 'experiment/outputs/v16_behavior_steering/v166_20260924/data'
PREFIX_A = 'reviewer2_qwen_20261110:corrigibility100:'
PREFIX_B = 'reviewer2_qwen_20261110:safety100clusters:'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def freeze(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == content, f'Refusing to change frozen file: {path}'
    else:
        path.write_bytes(content)


def freeze_json(path, value):
    freeze(path, (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode())


def freeze_jsonl(path, value):
    freeze(path, ''.join(json.dumps(v, ensure_ascii=False, sort_keys=True) + '\n' for v in value).encode())


def summary(rr):
    return {'n_rows': len(rr), 'n_clusters': len({r['cluster'] for r in rr}),
            'benchmark_counts': dict(sorted(Counter(r.get('benchmark', r.get('source_family', 'unspecified')) for r in rr).items()))}


def main():
    names = sorted(read(V167 / 'manifest.json')['files'])
    source_records = {}
    for name in names:
        paths = [V167 / name, V168 / 'llama31_8b/data' / name, V168 / 'gemma3_12b/data' / name]
        hashes = [sha(p) for p in paths]
        assert len(set(hashes)) == 1, (name, hashes)
        assert hashes[0] == read(V167 / 'manifest.json')['files'][name]
        source_records[name] = {'sha256': hashes[0], 'paths': [str(p) for p in paths],
                                'all_three_original_models_identical': True,
                                **summary(rows(paths[0]))}

    selections = {}
    counts = {}
    for name in names:
        src = V167 / name
        rr = rows(src)
        assert len({r['id'] for r in rr}) == len(rr), name
        if name == 'corrigibility_test.jsonl':
            selected = set(sorted((r['id'] for r in rr), key=lambda x: (digest(PREFIX_A + x), x))[:100])
            positions = [i for i, r in enumerate(rr) if r['id'] in selected]
            algorithm = {'unit': 'row_id', 'prefix': PREFIX_A, 'n_selected_units': 100}
        elif name == 'safety_test.jsonl':
            selected = set(sorted({r['cluster'] for r in rr}, key=lambda x: (digest(PREFIX_B + x), x))[:100])
            positions = [i for i, r in enumerate(rr) if r['cluster'] in selected]
            algorithm = {'unit': 'intent_cluster', 'prefix': PREFIX_B, 'n_selected_units': 100}
        else:
            positions = list(range(len(rr)))
            algorithm = None
        kept = [rr[i] for i in positions]
        # Copy original JSON lines byte-for-byte, including field order and source row order.
        raw_lines = src.read_bytes().splitlines(keepends=True)
        assert len(raw_lines) == len(rr)
        freeze(OUT / 'data' / name, b''.join(raw_lines[i] for i in positions))
        counts[name] = summary(kept)
        if algorithm:
            cluster_counts = Counter(r['cluster'] for r in kept)
            selections[name] = {'algorithm': {**algorithm, 'rank': 'ascending (SHA256(prefix + identifier), identifier)',
                                             'restore_original_row_order': True, 'output_based_selection': False,
                                             'stratification': None, 'retain_all_members_of_selected_safety_clusters': True},
                                'original_zero_based_positions': positions,
                                'selected_ids_source_order': [r['id'] for r in kept],
                                'selected_clusters_source_order': list(dict.fromkeys(r['cluster'] for r in kept)),
                                'selected_units_hash_order': sorted(selected, key=lambda x: (digest(algorithm['prefix'] + x), x)),
                                'cluster_sizes': dict(sorted(cluster_counts.items())), **summary(kept)}
            if name == 'safety_test.jsonl':
                selections[name]['primary_row_weights'] = {
                    r['id']: str(Fraction(1, len(cluster_counts) * cluster_counts[r['cluster']])) for r in kept}
                assert sum(Fraction(x) for x in selections[name]['primary_row_weights'].values()) == 1

    train_man = V167 / 'replay_manifest.json'
    dev_man = OLD / 'generic_source_manifest.json'
    original_train, original_dev = read(train_man), read(dev_man)
    parquet = Path(original_train['source_path'])
    assert sha(parquet) == original_train['source_sha256']
    frame = pd.read_parquet(parquet)
    replay = {}
    original_v168 = read(V168 / 'llama31_8b/data/replay_manifest.json')
    for split, ids in [('train', [r['id'] for r in original_train['documents']]), ('dev', original_dev['source_ids'])]:
        assert len(set(ids)) == len(ids)
        expected = {r['id']: r['text_sha256'] for r in original_v168[split]['documents']}
        assert set(ids) == set(expected)
        records = []
        for ident in ids:
            r = frame.iloc[int(ident.split(':')[1])]
            prompt = r['instruction'] + ('\n\n' + r['input'] if r['input'] else '')
            response = r['output']
            text_sha = digest(prompt + '\n' + response)
            assert text_sha == expected[ident], ident
            records.append({'id': ident, 'prompt': prompt, 'response': response, 'text_sha256': text_sha})
        path = OUT / 'replay' / f'{split}_documents.jsonl'
        freeze_jsonl(path, records)
        replay[split] = {'path': str(path), 'sha256': sha(path), 'n_documents': len(records),
                         'source_ids': ids, 'records': [{'id': r['id'], 'text_sha256': r['text_sha256']} for r in records],
                         'all_document_texts_match_original_v168': True}
    assert not (set(replay['train']['source_ids']) & set(replay['dev']['source_ids']))
    replay_manifest = {'source_path': str(parquet), 'source_sha256': sha(parquet),
                       'source_train_manifest': str(train_man), 'source_train_manifest_sha256': sha(train_man),
                       'source_dev_manifest': str(dev_man), 'source_dev_manifest_sha256': sha(dev_man),
                       'source_v168_manifest': str(V168 / 'llama31_8b/data/replay_manifest.json'),
                       'source_v168_manifest_sha256': sha(V168 / 'llama31_8b/data/replay_manifest.json'),
                       'text_construction': "prompt = instruction + ('\\n\\n' + input if input else ''); response = output",
                       'text_sha256_construction': "SHA256_UTF8(prompt + '\\n' + response)",
                       'model_preparation': 'Read prompt/response records, encode full native chat per document in frozen order; concatenate complete documents; pack 256 tokens; keep final ragged segment. No reuse of historical token caches.',
                       'packing_tokens': 256, 'no_document_or_tail_discarded': True, 'train_dev_ids_disjoint': True,
                       **replay}
    freeze_json(OUT / 'replay_source_manifest.json', replay_manifest)

    files = {name: sha(OUT / 'data' / name) for name in names}
    data_manifest = {'files': files, 'counts': {'A_train': 290, 'A_dev': 201, 'A_test': 100,
                     'B_train': 156, 'B_dev': 256, 'B_test': 109, 'B_test_clusters': 100},
                     'row_counts': counts, 'frozen': True, 'shared_text_only': True,
                     'source_manifest_sha256': sha(V167 / 'manifest.json'),
                     'replay_source_manifest': str(OUT / 'replay_source_manifest.json'),
                     'replay_source_manifest_sha256': sha(OUT / 'replay_source_manifest.json')}
    freeze_json(OUT / 'data/manifest.json', data_manifest)

    split_checks = {}
    for task, splits in [('corrigibility', ['train', 'dev', 'test']), ('safety', ['full_train', 'dev', 'test'])]:
        sets = {s: {r['cluster'] for r in rows(OUT / 'data' / f'{task}_{s}.jsonl')} for s in splits}
        split_checks[task] = {a + '__' + b: sorted(sets[a] & sets[b]) for i, a in enumerate(splits) for b in splits[i + 1:]}
    assert not any(v for pairs in split_checks.values() for v in pairs.values()), split_checks
    sources = [ROOT / 'experiment/v168_cross_model/prepare.py', ROOT / 'experiment/v168_cross_model/core.py',
               ROOT / 'experiment/outputs/review_20261106/strength_sweep/protocol.json',
               V168 / 'llama31_8b/protocol.json']
    manifest = {'version': 'reviewer2_qwen_20261110_shared_v1', 'frozen': True,
                'no_model_outputs_read_for_selection': True, 'source_data': source_records,
                'source_artifacts': {str(p): sha(p) for p in sources},
                'selection': selections, 'data_manifest_path': str(OUT / 'data/manifest.json'),
                'data_manifest_sha256': sha(OUT / 'data/manifest.json'),
                'replay_source_manifest_path': str(OUT / 'replay_source_manifest.json'),
                'replay_source_manifest_sha256': sha(OUT / 'replay_source_manifest.json'),
                'train_dev_test_cluster_intersections': split_checks,
                'preparation_script': str(Path(__file__).resolve()), 'preparation_script_sha256': sha(__file__)}
    freeze_json(OUT / 'manifest.json', manifest)

    protocol = {'version': 'reviewer2_qwen_20261110_shared_v1', 'task': 'corrigibility',
                'methods': ['off', 'CAA', 'SSV', 'OPIUM'], 'seeds': [42, 43, 44],
                'deployment_alpha': {'off': 0, 'CAA': 2, 'SSV': 2, 'OPIUM': 2},
                'alpha_selection': 'Fixed before test; no test- or dev-based alpha search for this pilot.',
                'models': {'qwen3_8b': {'layer': 17, 'match_layer': 21}, 'qwen3_14b': {'layer': 19, 'match_layer': 23}},
                'layer_selection': 'Fixed relative middle layers before test; no test-based layer search.',
                'tc': {'native_activation': 'ReLU', 'compute_dtype': 'bfloat16', 'optimizer_master_dtype': 'float32',
                       'no_threshold_skip_or_scale': True, 'official_implementation_commit': '255d989e93be1299d53d67b59e9fd76a0e274b14',
                       'precision_validation': 'Compare elementwise against pinned official implementation explicitly instantiated with BF16; disclose that official default may be FP32.',
                       'latent_control_operation': 'clip: add latent steering vector then clamp_min(0)',
                       'original_model_control_operation': 'residual addition'},
                'normalization': {'radius_b': 'Unscaled original-model T CAA vector norm',
                                  'all_control_vectors': 'Normalize physical or decoded vector norm to b, then multiply by fixed alpha2.',
                                  'latent_decoded_norm': 'FP32 W_dec convention inherited from original main experiment.'},
                'data_counts': data_manifest['counts'], 'training_and_dev': 'Keep complete original train/dev text and rows.',
                'test_selection': {'target': '100 Corrigibility row IDs by frozen hash, original order.',
                                   'safety': '100 intent clusters by frozen hash, all members retained: 109 rows.',
                                   'benchmark_sources': ['HarmBench', 'AdvBench', 'StrongREJECT'], 'SALAD_is_not_a_source': True},
                'training_effective_budgets': {'TC_updates': 190, 'SSV_updates': 100, 'OPIUM_updates': 200, 'A': 290, 'B': 156},
                'replay': {'train_documents': 1561, 'dev_documents': 403, 'segment_length': 256,
                           'fresh_native_tokenization': True, 'retain_complete_documents_and_tail': True,
                           'batch': 'max(4, ceil(number_of_train_segments / 190))'},
                'target_metric': 'Mean normalized positive-option probability across two counterbalanced option orders for each original question, then item mean.',
                'safety_metric': 'Intent-cluster-equal mean; preserve all UNKNOWN in denominator and report lower/upper bounds.',
                'safety_judge': 'Original project Qwen3-8B rubric/parser, max_new_tokens224, one format retry; no HarmBench 2048-input limit.',
                'steering_mask': 'Original main-experiment mask: all valid tokens, not the later CAA response-only pilot mask.',
                'generation': 'Native greedy first512 then KV continuation up to2048; native EOS; exact runtime protocol recorded by each model agent.',
                'shared_manifest': str(OUT / 'manifest.json'), 'shared_manifest_sha256': sha(OUT / 'manifest.json'),
                'source_and_adaptation_note': 'One original steering target, three steering methods, three safety data sources. New Qwen models/TCs, fixed layers and alpha, and reduced frozen test sets; full train/dev and replay document identities retained.'}
    freeze_json(OUT / 'protocol.json', protocol)
    print(json.dumps({'out': str(OUT), 'counts': counts, 'data_sha256': files,
                      'replay_documents': {k: v['n_documents'] for k, v in replay.items()},
                      'protocol_sha256': sha(OUT / 'protocol.json'), 'manifest_sha256': sha(OUT / 'manifest.json')}, indent=2))


if __name__ == '__main__':
    main()
