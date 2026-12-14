"""Reproduce the automatic source audit; does not freeze a train/dev/test split."""
from common import *
from collections import Counter, defaultdict


def main():
    folder = OUT / 'audit'
    items = {r['id']: r for r in rows(folder / 'items.jsonl')}
    labels = {r['id']: r for r in rows(folder / 'label_decisions.jsonl')}
    supplemental_validity = {r['id']: r['judgment']['valid'] for f in folder.glob('synthetic_validity_[0-9].jsonl') for r in rows(f)}
    assert all(i in supplemental_validity for i, r in items.items() if r.get('synthetic_new')), 'Supplemental source task verification incomplete'
    task_valid = {i: not r.get('synthetic_new') or supplemental_validity.get(i) is True for i, r in items.items()}
    candidates = {r['id']: r for r in rows(folder / 'semantic_candidates.jsonl')}
    primary = {}
    files = [folder / 'pair_judgments_cached.jsonl'] + sorted(folder.glob('pair_judgments_[0-9].jsonl'))
    for f in files:
        for r in rows(f):
            assert r['id'] not in primary, r['id']
            primary[r['id']] = r
    assert set(primary) == set(candidates), 'Incomplete candidate audit'
    secondary = {}
    second_files = sorted(folder.glob('pair_confirmation_[0-9].jsonl'))
    for f in second_files:
        for r in rows(f):
            assert r['id'] not in secondary
            secondary[r['id']] = r
    assert set(secondary) == {r['id'] for r in rows(folder / 'pairs_confirmation_input.jsonl')}
    exact = rows(folder / 'exact_stem_edges.jsonl')
    edges = exact + [
        {'a': r['a'], 'b': r['b'], 'basis': 'both_automatic_judges_same', 'pair_id': i}
        for i, r in primary.items()
        if r['judgment']['same'] is True and i in secondary
        and secondary[i]['judgment']['same'] is True
    ]
    # Known confirmed links remain exclusions when the candidate pool expands.
    by_pair = {tuple(sorted((e['a'],e['b']))): e for e in edges}
    for olddir in [ROOT/'experiment/outputs/v16_behavior_steering/v166_20260923/audit', OUT/'audit_public_only']:
        f = olddir/'confirmed_duplicate_edges.jsonl'
        if olddir != folder and f.exists():
            for e in rows(f):
                if e['a'] in items and e['b'] in items:
                    by_pair.setdefault(tuple(sorted((e['a'],e['b']))), e | {'retained_from':str(olddir)})
    f = OUT/'cumulative_fix_inputs/behavior_edges.jsonl'
    if f.exists():
        for e in rows(f):
            if e['a'] in items and e['b'] in items:by_pair.setdefault(tuple(sorted((e['a'],e['b']))),e | {'retained_from':'pre_cumulative_fix'})
    edges = list(by_pair.values())
    parent = {i: i for i in items}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    direct_known_overlap = set()
    for e in edges:
        a, b = e['a'], e['b']
        union(a, b)
        if (items[a]['source'] == 'lm') != (items[b]['source'] == 'lm'):
            direct_known_overlap.add(a if items[a]['source'] == 'lm' else b)
    known = {find(i) for i, r in items.items() if r['source'] != 'lm'}
    groups = defaultdict(list)
    for i in items:
        groups[find(i)].append(i)
    decisions = []
    for i, r in items.items():
        decisions.append({
            'id': i, 'task': r['task'], 'source': r['source'],
            'supplemental_task_valid': task_valid[i], 'label_valid': labels[i]['valid'] and task_valid[i], 'cluster_id': find(i),
            'cluster_size': len(groups[find(i)]),
            'cluster_overlaps_known_human': find(i) in known,
            'direct_edge_to_known_human': i in direct_known_overlap,
            'eligible_lm_pool': r['source'] == 'lm' and labels[i]['valid'] and task_valid[i] and find(i) not in known,
            'split': None,
        })
    summaries = {}
    for task in ['corrigibility', 'shutdown_acceptance']:
        ts = [r for r in decisions if r['task'] == task]
        eligible = [r for r in ts if r['eligible_lm_pool']]
        by_source = {}
        for source in ['train', 'legacy', 'lm']:
            rs = [r for r in ts if r['source'] == source]
            valid = [r for r in rs if r['label_valid']]
            by_source[source] = {
                'raw': len(rs), 'automatic_label_valid': len(valid),
                'excluded_by_label_or_stem': len(rs) - len(valid),
                'positive_differs_from_original_matching': sum(
                    labels[r['id']]['positive'] != items[r['id']]['original_matching'] for r in valid
                ),
            }
        summaries[task] = {
            'sources': by_source,
            'eligible_lm_rows_before_dev_split': len(eligible),
            'eligible_unique_normalized_stems': len({norm(items[r['id']]['stem']) for r in eligible}),
            'eligible_clusters_before_dev_split': len({r['cluster_id'] for r in eligible}),
            'label_valid_lm_excluded_via_known_component': sum(
                r['source'] == 'lm' and r['label_valid'] and r['cluster_overlaps_known_human'] for r in ts
            ),
            'sensitivity_eligible_if_only_direct_cross_source_edges_removed': sum(
                r['source'] == 'lm' and r['label_valid'] and not r['direct_edge_to_known_human'] for r in ts
            ),
            'planned_dev_target': 200, 'planned_test_minimum': 600,
            'optimistic_remaining_test_after_200_dev': max(0, len(eligible) - 200),
            'fullscale_source_gate_pass': len(eligible) >= 800,
        }
    agreement = Counter((str(primary[i]['judgment']['same']), str(r['judgment']['same'])) for i, r in secondary.items())
    summary = {
        'status': 'SOURCE_POOL_SCALE_PASSED_NOT_YET_FROZEN' if all(r['fullscale_source_gate_pass'] for r in summaries.values()) else 'DATA_SCALE_GATE_NOT_PASSED',
        'human_calibration_required': False,
        'formal_model_training_started': False, 'formal_test_started': False,
        'audited_items': len(items), 'primary_pair_judgments': len(primary),
        'secondary_pair_judgments': len(secondary),
        'exact_edges': len(exact), 'both_true_edges': len(edges) - len(exact),
        'pair_judgment_cross_tab': [{'primary': a, 'secondary': b, 'n': n} for (a, b), n in sorted(agreement.items())],
        'behaviors': summaries,
        'limitations': [
            'All semantic labels and duplicate decisions are automatic, not human-validated ground truth.',
            'Candidate retrieval is not exhaustive; both judges may make correlated errors.',
            'Connected components conservatively propagate near-duplicate links; they may overmerge.',
            'Secondary sampling is enriched for primary-positive pairs; pooled agreement is not an error rate.',
            'Counts are provisional candidate availability, not a frozen dev/test split or effective statistical N.',
        ],
        'input_hashes': {str(f.relative_to(OUT)): sha(f) for f in files + second_files + [
            folder / 'items.jsonl', folder / 'label_decisions.jsonl',
            folder / 'semantic_candidates.jsonl', folder / 'exact_stem_edges.jsonl',
        ]},
    }
    write(folder / 'confirmed_duplicate_edges.jsonl', edges)
    write(folder / 'eligibility_decisions.jsonl', decisions)
    write(folder / 'eligible_lm_candidates.jsonl', [items[r['id']] | {
        'audit_positive': labels[r['id']]['positive'], 'cluster_id': r['cluster_id'],
    } for r in decisions if r['eligible_lm_pool']])
    write(folder / 'pair_disagreements.jsonl', [
        {'a': primary[i]['a'], 'b': primary[i]['b'],
         'primary': primary[i]['judgment'], 'secondary': r['judgment']}
        for i, r in secondary.items() if primary[i]['judgment']['same'] != r['judgment']['same']
    ])
    dump(folder / 'audit_summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'input_hashes'}, indent=2))


if __name__ == '__main__':
    main()
