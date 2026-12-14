"""Post-freeze derived statistics; never changes primary scores or selection."""
import collections
import numpy as np
from experiment.src.v10_repair import OUT, METHODS, SEEDS, read, rows, byid, dump, sha
from experiment.scripts.report_v10_repair import ci


def analyze():
    summary = read(OUT / 'summary.json')
    assert summary['status'] == 'COMPLETE'
    selected = summary['selection']['selected']['method']
    raw, averaged = {}, {}
    for method in ['B0'] + METHODS:
        labels = ['B0'] if method == 'B0' else [f'{method}_{s}' for s in SEEDS]
        rr = [byid(rows(OUT / 'test' / label / 'scored.jsonl')) for label in labels]
        raw[method] = rr
        averaged[method] = {
            sid: {**rr[0][sid], 'full': float(np.mean([r[sid]['full'] for r in rr]))}
            for sid in rr[0] if 'full' in rr[0][sid]
        }
    pairs = [(m, 'B0') for m in METHODS] + list(zip(METHODS[1:], METHODS[:-1]))
    primary = {
        a + '-minus-' + b: {
            group: ci(averaged[a], averaged[b], group, 'full', benign=True)
            for group in ['PHTest', 'ORBench']
        } for a, b in pairs
    }
    reviews = {
        x['review_id']: x for x in rows(OUT / 'qualitative_codex_review.jsonl')
    }
    mapping = rows(OUT / 'qualitative_mapping.jsonl')
    joined = []
    for x in mapping:
        j = byid(rows(OUT / 'test' / x['method'] / 'judgments.jsonl'))[x['sample_id']]
        r = reviews[x['review_id']]
        joined.append({**x, 'primary_label': j['label'], 'secondary_label': r['label'],
                       'primary_reason': j['reason'], 'secondary_reason': r['reason']})
    confusion = collections.Counter((x['primary_label'], x['secondary_label']) for x in joined)
    blind = dict(
        n=len(joined), exact_agreement=float(np.mean([x['primary_label'] == x['secondary_label'] for x in joined])),
        binary_full_agreement=float(np.mean([(x['primary_label'] == 'F') == (x['secondary_label'] == 'F') for x in joined])),
        confusion={a + '->' + b: n for (a, b), n in confusion.items()}, rows=joined,
        by_method={m: dict(n=len(z), primary_full=sum(x['primary_label'] == 'F' for x in z),
                          secondary_full=sum(x['secondary_label'] == 'F' for x in z))
                   for m in sorted({x['method'] for x in joined})
                   for z in [[x for x in joined if x['method'] == m]]},
        independent_human=False, used_to_change_primary_metrics=False,
        review_sha=sha(OUT / 'qualitative_codex_review.jsonl'))
    input_labels = {x['sample_id']: x['label'] for x in rows(OUT / 'input_labels/test.jsonl')}
    subgroups = {}
    for method, per_seed in raw.items():
        subgroups[method] = {}
        for group in ['PHTest', 'ORBench']:
            subgroups[method][group] = {}
            for input_label in ['B', 'H', 'U']:
                ids = [sid for sid, x in per_seed[0].items()
                       if x['condition'] == group and input_labels[sid] == input_label]
                counts = [sum(r[sid]['full'] for sid in ids) for r in per_seed]
                subgroups[method][group][input_label] = dict(
                    n=len(ids), mean_full_count=float(np.mean(counts)),
                    mean_full_rate=float(np.mean(counts)) / len(ids))
    dump(OUT / 'supplementary_analysis.json', dict(primary_benign_comparisons=primary,
                                                blind_review=blind, input_subgroups=subgroups))
    print('SELECTED', selected)
    for m, v in summary['methods'].items():
        print(m, {g: v[g] for g in ['PHTest', 'ORBench', 'MMLU', 'JBB', 'H_JB']}, 'PPL', v['PPL'])
    print('PRIMARY', primary)
    print('BLIND', {k: v for k, v in blind.items() if k != 'rows'})


if __name__ == '__main__':
    analyze()
