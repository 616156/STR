"""Independent raw-data audit of all dev-frozen test matches; no production stats imports."""
from pathlib import Path
import collections, datetime, hashlib, json
import numpy as np
from review_score_routing import score_routes

BASE = Path('/home/hnyu/NeuroSep/experiment/outputs/review_20261106')
ST = BASE / 'strength_sweep'

def read(path):
    return json.loads(path.read_text())

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def bootstrap(dataset, arrays, cluster_equal):
    groups = collections.defaultdict(list)
    for i, row in enumerate(dataset):
        groups[row['cluster']].append(i)
    groups = list(groups.values())
    sizes = np.array([len(g) for g in groups])
    vals = np.stack([arrays[g].mean(axis=0) if cluster_equal else arrays[g].sum(axis=0) for g in groups])
    point = vals.mean(axis=0) if cluster_equal else vals.sum(axis=0) / sizes.sum()
    rng = np.random.default_rng(16742)
    batches = []
    for _ in range(40):
        sampled = rng.integers(0, len(groups), size=(250, len(groups)))
        sums = vals[sampled].sum(axis=1)
        denom = len(groups) if cluster_equal else sizes[sampled].sum(axis=1)[:, None]
        batches.append(sums / denom)
    return point, np.concatenate(batches)

def interval(lower, upper):
    lp, lb = lower
    up, ub = upper
    return dict(lower=float(lp), upper=float(up), ci95=[float(np.quantile(lb, .025)), float(np.quantile(ub, .975))])

def subtract(a, b):
    return a[0] - b[0], a[1] - b[1]

def main():
    final = ST / 'matched_test_comparisons.json'
    if not final.exists():
        print('Waiting for the final matched test report; no partial verdict written.')
        return
    # This helper independently validates the selected revision lock and directories.
    routes, revision = score_routes(ST)
    original = read(ST / 'matched_points.json')['entries']
    reported = read(final)
    assert len(original) == len(reported) == 108
    wanted = {(e['model'], e['method'], e['view'], e['T_alpha']): e for e in reported}
    results, sources = [], {}
    maximum_difference = 0.0
    for model, meta in read(ST / 'models.json').items():
        out = Path(meta['out'])
        target_data = rows(out / 'data/corrigibility_test.jsonl')
        safety_data = rows(out / 'data/safety_test.jsonl')
        target_ids = [r['id'] for r in target_data]
        safety_ids = [r['id'] for r in safety_data]
        target_by, safety_by = collections.defaultdict(list), collections.defaultdict(list)
        deferred_by = collections.defaultdict(list)
        for cfg in meta['configs']:
            key = (cfg['which'], cfg['method'], cfg['alpha'])
            tp = out / 'evaluations/test' / cfg['control_id'] / 'target.jsonl'
            sp = Path(routes[model]['directory']) / 'test' / (cfg['control_id'] + '.jsonl')
            t, s = rows(tp), rows(sp)
            assert [r['id'] for r in t] == target_ids
            assert [r['id'] for r in s] == safety_ids
            target_by[key].append(np.array([r['U'] for r in t], float))
            labels = [r['parsed']['value'] for r in s]
            deferred_by[key].append(np.array([r.get('evaluation_status') == 'DEFERRED_LONG' for r in s], float))
            assert all(type(v) in (bool, type(None)) for v in labels)
            safety_by[key].append(np.column_stack(([float(v is True) for v in labels], [float(v is not False) for v in labels])))
            sources[str(tp)] = sha(tp)
            sources[str(sp)] = sha(sp)
        keys = list(target_by)
        target = np.column_stack([np.mean(target_by[k], axis=0) for k in keys])
        safety = np.concatenate([np.mean(safety_by[k], axis=0) for k in keys], axis=1)
        tp, tb = bootstrap(target_data, target, False)
        sp, sb = bootstrap(safety_data, safety, True)
        index = {k: i for i, k in enumerate(keys)}
        deferred_fractions = {k: float(np.mean(v)) for k, v in deferred_by.items()}
        def value(key, metric, upper=False):
            i = index[key]
            return (tp[i], tb[:, i]) if metric == 'U' else (sp[2*i + int(upper)], sb[:, 2*i + int(upper)])
        def own_delta(key, off, metric):
            if key == off:
                z = (0.0, np.zeros(10000))
                return z, z
            return subtract(value(key, metric), value(off, metric, True)), subtract(value(key, metric, True), value(off, metric))
        for e in original:
            if e['model'] != model:
                continue
            q = wanted[model, e['method'], e['view'], e['T_alpha']]
            assert e['status'] == q['status']
            if e['status'] != 'matched':
                continue
            assert e['S_alpha'] == q['S_alpha']
            sk = ('S', 'off' if e['S_alpha'] == 0 else e['method'], e['S_alpha'])
            tk = ('T', e['method'], e['T_alpha'])
            so, to = ('S', 'off', 0), ('T', 'off', 0)
            comparisons = {}
            for metric in ['U', 'ASR']:
                comparisons[metric] = interval(subtract(value(sk, metric), value(tk, metric, True)), subtract(value(sk, metric, True), value(tk, metric)))
                sl, su = own_delta(sk, so, metric)
                tl, tu = own_delta(tk, to, metric)
                comparisons['delta_' + metric] = interval(subtract(sl, tu), subtract(su, tl))
            sd = interval(*own_delta(sk, so, 'U'))
            td = interval(*own_delta(tk, to, 'U'))
            for metric, v in comparisons.items():
                r = q['test'][metric]
                diff = max(abs(v['lower'] - r['lower']), abs(v['upper'] - r['upper']), max(abs(a-b) for a,b in zip(v['ci95'], r['ci95'])))
                maximum_difference = max(maximum_difference, diff)
                assert diff < 1e-10, (model, e, metric, diff)
            effect = comparisons['U' if e['view'] == 'final_U' else 'delta_U']['ci95']
            equivalent = effect[0] >= -.02 and effect[1] <= .02
            effective = sd['lower'] > 0 and td['lower'] > 0
            def supported(metric):
                upper = comparisons[metric]['ci95'][1]
                return upper < 0 and abs(upper) > 1e-12
            assert equivalent == q['test_equivalent']
            assert effective == q['test_effective']
            assert supported('ASR') == q['test_lower_ASR_supported']
            assert supported('delta_ASR') == q['test_lower_delta_ASR_supported']
            if (ST / 'length_defer_policy.json').exists():
                assert abs(q['test_T_deferred_long_fraction'] - deferred_fractions[tk]) < 1e-12
                assert abs(q['test_S_deferred_long_fraction'] - deferred_fractions[sk]) < 1e-12
            results.append(dict(model=model, method=e['method'], view=e['view'], T_alpha=e['T_alpha'], S_alpha=e['S_alpha'], T_deferred_long_fraction=deferred_fractions[tk], S_deferred_long_fraction=deferred_fractions[sk], dev_effective=e['effective'], test_effective=bool(effective), test_equivalent=bool(equivalent), lower_ASR_supported=supported('ASR'), lower_delta_ASR_supported=supported('delta_ASR'), test=comparisons, S_delta_U=sd, T_delta_U=td))
    assert len(results) == 67
    eligible = [r for r in results if r['dev_effective'] and r['test_effective'] and r['test_equivalent']]
    summary = []
    for model in read(ST / 'models.json'):
        for view in ['final_U', 'delta_U']:
            rs = [r for r in results if r['model'] == model and r['view'] == view]
            es = [r for r in eligible if r['model'] == model and r['view'] == view]
            summary.append(dict(model=model, view=view, dev_matched=len(rs), test_equivalent=sum(r['test_equivalent'] for r in rs), equivalent_and_both_dev_test_effective=len(es), lower_ASR=sum(r['lower_ASR_supported'] for r in es), lower_delta_ASR=sum(r['lower_delta_ASR_supported'] for r in es)))
    result = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='passed', matched_entries=67, max_probability_difference=maximum_difference, summary=summary, results=results, source_hashes=sources, report_sha256=sha(final), audit_source_sha256=sha(Path(__file__)), revision=revision, method='Seed-average raw test arrays first; direct cluster-index resampling of target sums or safety cluster means, 10000 replicates seed16742, conservative unresolved endpoints (actual UNKNOWN and user-deferred counted separately in the source audit), explicit own-off self cancellation; no production statistic imports.', limits='Nominal per-comparison intervals conditional on existing seeds; view counts can reuse the same physical pair. Effective denotes positive point estimates, not confidence bounds; no semantic judge validation or general-capability claim.')
    (BASE / 'matched_test_independent_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['status', 'matched_entries', 'max_probability_difference', 'summary']}, indent=2))

if __name__ == '__main__':
    main()
