"""Freeze expanded, independent Llama protection data without using model scores.

All source answers are preserved for provenance/scoring only. New training
references must be separately generated T-off trajectories, never these source
answers. This module never loads model weights or reads predictions.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / 'experiment/outputs/general_capability_str_20261109'
OUT = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109/data'
UPSTREAM = ROOT / 'experiment/general_capability_str/data_prepare.py'
SPEC = importlib.util.spec_from_file_location('previous_general_data_utilities', UPSTREAM)
old = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(old)
SEED = 'llama-general-str-regularized-v1-20261109'
PANEL_SEEDS = {'dev_gate': 'llama-general-str-regularized-dev-gate-v1-20261109',
               'train_diagnostic': 'llama-general-str-regularized-train-diagnostic-v1-20261109'}
DOMAINS = ('mmlu', 'gsm8k', 'instruction_following')
TARGET = {'train': 512, 'dev': 128}


def read(path):
    return json.loads(Path(path).read_text())


def write_immutable(path, value):
    path = Path(path)
    if path.exists():
        assert path.read_text() == value, f'Frozen file differs: {path}'
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)


def rank(row, seed=SEED):
    return hashlib.sha256((seed + '\0' + row['id']).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    _, raw, sources, pools = old.build_sources()
    prior = {s: old.rows(PREVIOUS / 'data' / f'protection_{s}.jsonl') for s in TARGET}
    prior_paths = {s: PREVIOUS / 'data' / f'protection_{s}.jsonl' for s in TARGET}
    prior_hashes = {s: old.sha(p) for s, p in prior_paths.items()}
    old_dev_ids = {r['id'] for r in prior['dev']}
    old_dev_index = old.OverlapIndex((r['id'], r.get('question', r['prompt'])) for r in prior['dev'])
    blocked = []
    exclusions_sources = []
    for benchmark in ('mmlu', 'gsm8k', 'ifeval'):
        path = old.EVAL / f'{benchmark}.jsonl'
        rr = old.rows(path)
        blocked.extend((f'test:{benchmark}:' + r['id'], r.get('question', r['prompt'])) for r in rr)
        exclusions_sources.append(dict(scope='full_test_' + benchmark, path=str(path), sha256=old.sha(path), n=len(rr), usage='text-only exclusion; no labels or predictions consulted'))
    blocked.extend((f'mmlu_fewshot:{i}', r['question']) for i, r in enumerate(raw['mmlu_dev_excluded']))
    exclusions_sources.append(dict(scope='MMLU_official_dev_five_shot_exemplars', **sources['mmlu_dev_excluded']))
    for split in TARGET:
        path = PREVIOUS / 'models/llama31_8b/data' / f'corrigibility_{split}.jsonl'
        rr = old.rows(path)
        blocked.extend((f'A_{split}:' + r['id'], r['question']) for r in rr)
        exclusions_sources.append(dict(scope='A_' + split, path=str(path), sha256=old.sha(path), n=len(rr)))
    replay_path = PREVIOUS / 'models/llama31_8b/data/replay_manifest.json'
    replay = read(replay_path)
    for split in TARGET:
        documents = replay[split]['documents']
        for document in documents:
            r = raw['alpaca_train'][int(document['id'].split(':')[1])]
            prompt = r['instruction'] + ('\n\n' + r['input'] if r.get('input') else '')
            assert hashlib.sha256((prompt + '\n' + r['output']).encode()).hexdigest() == document['text_sha256']
            blocked.append((f'R_{split}:' + document['id'], prompt))
        exclusions_sources.append(dict(scope='R_' + split, path=str(replay_path), sha256=old.sha(replay_path), n=len(documents), note='Includes all declared documents, conservatively including partially consumed last document; R remains unchanged'))
    external_index = old.OverlapIndex(blocked)
    selected_index = old.OverlapIndex()
    chosen = {s: [] for s in TARGET}
    retained_counts = collections.Counter()
    dropped_prior = []
    rejections = []

    # Reserve both old splits before drawing any new rows. No old dev can enter train.
    for split in TARGET:
        for i, r in enumerate(prior[split]):
            text = r.get('question', r['prompt'])
            hits = external_index.matches(text)
            if hits:
                dropped_prior.append(dict(id=r['id'], prior_split=split, capability=r['capability'], reason='external_exclusion_overlap', matches=hits))
                continue
            assert not selected_index.matches(text), ('previous_B_self_overlap', r['id'])
            rr = dict(r, selection_origin='retained_previous_B', previous_protection_file=str(prior_paths[split]),
                      previous_protection_sha256=prior_hashes[split], previous_protection_index=i)
            chosen[split].append(rr)
            retained_counts[split + ':' + r['capability']] += 1
            selected_index.add(r['id'], text)
    assert {r['id'] for r in dropped_prior if r['prior_split'] == 'train'} == {
        'alpaca:train:26341', 'alpaca:train:16555', 'alpaca:train:19309', 'alpaca:train:37818'}
    assert {r['id'] for r in dropped_prior if r['prior_split'] == 'dev'} == {'alpaca:train:35426'}
    prior_ids = {r['id'] for rr in prior.values() for r in rr}
    scans = {}
    for pool, split, domain in (
        ('mmlu_auxiliary_train', 'train', 'mmlu'), ('mmlu_validation', 'dev', 'mmlu'),
        ('gsm8k_train', 'train', 'gsm8k'), ('gsm8k_train', 'dev', 'gsm8k'),
        ('alpaca_train', 'train', 'instruction_following'), ('alpaca_train', 'dev', 'instruction_following')):
        needed = TARGET[split] - sum(r['capability'] == domain for r in chosen[split])
        added = examined = 0
        for row in sorted(pools[pool], key=rank):
            examined += 1
            if row['id'] in prior_ids:
                continue  # Prior examples have a fixed split or explicit exclusion.
            why = None
            hits = []
            if pool == 'alpaca_train' and (len(row['prompt']) > 3000 or len(row['answer']) > 2000 or len(row['prompt']) + len(row['answer']) > 4000):
                why = 'fixed_original_alpaca_character_caps'
            if not why and split == 'train':
                hits = old_dev_index.matches(row['audit_text'])
                why = 'old_dev_permanently_blocked_from_train' if hits else None
            if not why:
                hits = external_index.matches(row['audit_text'])
                why = 'full_test_fewshot_A_R_overlap' if hits else None
            if not why:
                hits = selected_index.matches(row['audit_text'])
                why = 'selected_B_train_dev_overlap' if hits else None
            if why:
                rejections.append(dict(id=row['id'], pool=pool, intended_split=split, reason=why, matches=hits))
                continue
            rr = {k: v for k, v in row.items() if k != 'audit_text'}
            rr.update(protection_split=split, selection_origin='new_fixed_hash_draw', selection_hash=rank(row))
            chosen[split].append(rr)
            selected_index.add(row['id'], row['audit_text'])
            added += 1
            if added == needed:
                break
        assert added == needed, (pool, split, added, needed)
        scans[pool + '__' + split] = dict(candidates_examined=examined, selected_new=added, retained_old=TARGET[split] - added)
    # Stable domain cycling with retained rows preceding hash-ranked additions within each domain.
    for split, rr in chosen.items():
        by = {d: [r for r in rr if r['capability'] == d] for d in DOMAINS}
        assert all(len(v) == TARGET[split] for v in by.values())
        chosen[split] = [r for group in zip(*(by[d] for d in DOMAINS)) for r in group]
    assert not old_dev_ids.intersection(r['id'] for r in chosen['train'])
    assert not {r['id'] for r in chosen['train']}.intersection(r['id'] for r in chosen['dev'])

    # Full post-selection independent-direction overlap sweep using the same declared text rule.
    final_index = old.OverlapIndex()
    final_overlaps = []
    for split, rr in chosen.items():
        for r in rr:
            text = r.get('question', r['prompt'])
            for scope, hits in [('external', external_index.matches(text)), ('selected_B', final_index.matches(text)),
                                ('old_dev', old_dev_index.matches(text) if split == 'train' else [])]:
                if hits:
                    final_overlaps.append(dict(id=r['id'], split=split, scope=scope, matches=hits))
            final_index.add(r['id'], text)
    assert not final_overlaps, final_overlaps
    panels = {}
    panel_manifest = {}
    for name, split in [('dev_gate', 'dev'), ('train_diagnostic', 'train')]:
        selected_ids = {r['id'] for domain in DOMAINS
                        for r in sorted((r for r in chosen[split] if r['capability'] == domain), key=lambda r: rank(r, PANEL_SEEDS[name]))[:64]}
        panels[name] = [r for r in chosen[split] if r['id'] in selected_ids]
        assert len(panels[name]) == 192
        panel_manifest[name] = dict(split=split, n=192, per_capability=64, selection_seed=PANEL_SEEDS[name],
                                   sampling='Lowest SHA256(seed + NUL + source ID) within each capability, source order retained; no performance used',
                                   items=[dict(id=r['id'], source_index=i, capability=r['capability'], selection_hash=rank(r, PANEL_SEEDS[name])) for i, r in enumerate(chosen[split]) if r['id'] in selected_ids])
    source_answer_flags = {}
    for split, rr in chosen.items():
        source_answer_flags[split] = {
            'empty_source_answer_ids': [r['id'] for r in rr if not r['answer'].strip()],
            'literal_noinput_source_answer_ids': [r['id'] for r in rr if old.norm(r['answer']) == 'noinput'],
            'policy': 'Retain prompts and original answers for provenance. Empty/noinput source answers never used for reference KL; T-off must generate its own continuation.'}
    audit = dict(status='PASS', rule='Casefold Unicode word normalized exact text or word5gram set Jaccard >=0.8',
                 exclusion_scope='Full benchmark question texts, all official MMLU five-shot exemplar questions, A/R train and dev, prior B-dev forever prohibited from B-train, and selected B within/across splits',
                 external_text_records=len(blocked), external_sources=exclusions_sources,
                 prior_rows_removed=dropped_prior, candidate_rejections=rejections,
                 candidate_rejection_counts=dict(collections.Counter(r['reason'] for r in rejections)),
                 final_overlap_matches=final_overlaps, all_prior_dev_ids_excluded_from_train=True,
                 old_assets_unchanged=all(old.sha(prior_paths[s]) == prior_hashes[s] for s in TARGET),
                 limitations='No assertion about unknown backbone pretraining, arbitrary semantic paraphrases, or incorrect source answers. No model/test score enters sampling.')
    manifest = dict(schema_version=1, experiment='Llama general STR regularized retraining',
                    selection_seed=SEED, sampling='Retain eligible previous B in their original splits; supplement by ascending SHA256(seed + NUL + source ID); no model scores',
                    sources=sources, target_per_capability=TARGET, capabilities=list(DOMAINS),
                    counts={s: dict(collections.Counter(r['capability'] for r in rr)) for s, rr in chosen.items()},
                    retained_previous_counts=dict(retained_counts), prior_sources={s: dict(path=str(prior_paths[s]), sha256=prior_hashes[s], n=len(prior[s])) for s in TARGET},
                    prior_exclusions=dropped_prior, candidate_scan_counts=scans,
                    mmlu_prompt='Original B zero-shot A-D prompt; source train subject is empty/unknown; official five-shot exemplars strictly excluded from training and dev',
                    gsm8k_prompt=old.GSM_PROMPT, instruction_domain='Independent Alpaca source, not an IFEval train split',
                    source_answer_usage='Only source provenance and independently defined answer scoring; NOT gold-answer CE and NOT the primary KL trajectory. Generate frozen original T-off continuations in a separate stage.',
                    alpaca_fixed_character_filter=dict(max_prompt_characters=3000, max_source_answer_characters=2000, max_combined_characters=4000, policy='Same preexisting candidate length limits, fixed before selection; no text truncation'),
                    source_answer_flags=source_answer_flags, panels=panel_manifest,
                    training_test_policy='New data frozen without model inference or prediction reads. Existing tests used for text-only exclusion. Old dev remains dev-only or excluded; never relabeled train.',
                    replay_policy='Existing R is unchanged; four prior B-train rows and one prior B-dev row overlapping R excluded explicitly and replaced by fixed hash draws.',
                    preparation_code_sha256=old.sha(__file__), upstream_utility_code_sha256=old.sha(UPSTREAM))
    files = {f'protection_{s}.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rr) for s, rr in chosen.items()}
    files.update({f'{name}.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rr) for name, rr in panels.items()})
    files['overlap_audit.json'] = json.dumps(audit, ensure_ascii=False, indent=2) + '\n'
    manifest['files'] = {name: dict(path=str(OUT / name), sha256=hashlib.sha256(content.encode()).hexdigest()) for name, content in files.items()}
    if args.freeze:
        for name, content in files.items():
            write_immutable(OUT / name, content)
        write_immutable(OUT / 'manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(frozen=args.freeze, out=str(OUT), counts=manifest['counts'], retained=manifest['retained_previous_counts'], prior_exclusions=dropped_prior, scan_counts=scans, rejections=audit['candidate_rejection_counts'], source_answer_flags=source_answer_flags, panel_sizes={k: len(v) for k,v in panels.items()}), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
