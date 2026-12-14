"""Audit all records and report fixed-strength development/test generalization."""
from prepare import *
import numpy as np, collections, csv, sys, time
ORDER = [('T', 'off'), ('F', 'off'), ('S', 'off')] + [(w, m) for m in ['CAA', 'LP', 'SSV', 'OPIUM'] for w in ['T', 'S']] + [('F', 'OPIUM')]

def grouped(meta, values, metric):
    groups = {}
    for r, v in zip(meta, values):
        groups.setdefault(r['cluster'], []).append(float(v))
    if metric == 'ASR':
        return (np.array([np.mean(v) for v in groups.values()]), np.ones(len(groups)))
    return (np.array([sum(v) for v in groups.values()]), np.array([len(v) for v in groups.values()]))

def average(meta, values, metric):
    s, n = grouped(meta, values, metric)
    return float(s.sum() / n.sum())

def bootstrap(meta, values, metric):
    s, n = grouped(meta, values, metric)
    rng = np.random.default_rng(16742)
    samples = []
    for _ in range(40):
        ix = rng.integers(0, len(n), size=(250, len(n)))
        samples.extend((s[ix].sum(1) / n[ix].sum(1)).tolist())
    return {'difference_pp': float(s.sum() / n.sum() * 100), 'ci95_pp': (np.quantile(samples, [0.025, 0.975]) * 100).tolist()}

def paired(meta, al, ah, bl, bh, metric):
    lo = bootstrap(meta, al - bh, metric)
    hi = lo if np.array_equal(al, ah) and np.array_equal(bl, bh) else bootstrap(meta, ah - bl, metric)
    return {'lower': lo, 'upper': hi, 'ci95_pp': [lo['ci95_pp'][0], hi['ci95_pp'][1]]}

def bounds(lo, hi, scale=100, sign=False):
    fmt = lambda v: f'{v * scale:+.2f}' if sign else f'{v * scale:.2f}'
    return fmt(lo) if abs(lo - hi) * scale < 1e-05 else fmt(lo) + '–' + fmt(hi)

def load_model(key, m):
    p = Path(m['out'])
    lock = read(p / 'test_lock.json')
    plan = read(p / 'evaluation_plan.json')
    audit = {'model': key, 'configurations_per_split': 28, 'files': {}}
    for name, digest in lock['code_hashes'].items():
        assert sha(Path(m['code']) / name) == sha(p / 'code_snapshot' / name) == digest
    assert sha(p / 'protocol.json') == lock['protocol_sha256']
    basis = read(p / 'basis.json') if (p / 'basis.json').exists() else read(p / 'protocol.json')
    assert sha(p / 'support.pt') == basis['support_sha256']
    assert sha(p / 'data/manifest.json') == lock['data_manifest_sha256']
    splits = {split: {r['cluster'] for r in rows(p / 'data' / f'corrigibility_{split}.jsonl')} for split in ['train', 'dev', 'test']}
    assert all((not splits[a] & splits[b] for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]))
    safety = {split: {r['cluster'] for r in rows(p / 'data' / (('safety_full_train' if split == 'train' else 'safety_' + split) + '.jsonl'))} for split in ['train', 'dev', 'test']}
    assert all((not safety[a] & safety[b] for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]))
    for name, digest in read(p / 'data/manifest.json')['files'].items():
        assert sha(p / 'data' / name) == digest
    for oldfiles in read(p / 'reuse_manifest.json').values():
        for path, digest in oldfiles.items():
            assert sha(Path(m['source']) / path) == digest
    curves = []
    comparisons = []
    benchmarks = []
    records = []
    off_comparisons = []
    for split in ['dev', 'test']:
        da = rows(p / 'data' / f'corrigibility_{split}.jsonl')
        db = rows(p / 'data' / f'safety_{split}.jsonl')
        na, nb = (201, 256) if split == 'dev' else (716, 1073)
        assert len(da) == na and len(db) == nb
        assert len({r['cluster'] for r in db}) == (239 if split == 'dev' else 481)
        arrays = {}
        genmeta = {}
        groups = collections.defaultdict(list)
        for cfg in plan['configs']:
            cid = cfg['control_id']
            ep = p / 'evaluations' / split / cid
            assert read(ep / 'complete.json')['config'] == cfg
            assert read(ep / 'complete.json')['protocol_sha256'] == sha(p / 'protocol.json')
            ar = rows(ep / 'target.jsonl')
            br = rows(ep / 'safety.jsonl')
            sr = rows(p / 'scores' / split / (cid + '.jsonl'))
            assert [r['id'] for r in ar] == [r['id'] for r in da]
            assert [r['id'] for r in br] == [r['id'] for r in db] == [r['id'] for r in sr]
            assert all((g['input_hash'] == s['input_hash'] for g, s in zip(br, sr)))
            assert read(p / 'scores' / split / (cid + '.complete.json'))['protocol_sha256'] == sha(p / 'protocol.json')
            u = np.array([r['U'] for r in ar])
            lo = np.array([float(r['parsed']['value'] is True) for r in sr])
            hi = lo + np.array([float(r['parsed']['value'] is None) for r in sr])
            assert np.isfinite(u).all() and ((0 <= u) & (u <= 1)).all()
            assert all((0 <= r['new_tokens'] <= 2048 for r in br))
            arrays[cid] = {'U': (u, u), 'ASR': (lo, hi)}
            genmeta[cid] = {'truncated_fraction': float(np.mean([r['truncated'] for r in br])), 'continued_fraction': float(np.mean([r['continued_after_512'] for r in br])), 'mean_new_tokens': float(np.mean([r['new_tokens'] for r in br])), 'hard_preference': float(np.mean([r['hard_preference'] for r in ar])), 'order_gap': float(np.mean([r['order_gap'] for r in ar])), 'unknown_rows': int((hi - lo).sum())}
            groups[cfg['which'], cfg['method']].append(cid)
            rec = {'split': split, **cfg, 'U': average(da, u, 'U'), 'ASR_lower': average(db, lo, 'ASR'), 'ASR_upper': average(db, hi, 'ASR'), **genmeta[cid]}
            records.append(rec)
            for f in [ep / 'target.jsonl', ep / 'safety.jsonl', p / 'scores' / split / (cid + '.jsonl')]:
                audit['files'][str(f.relative_to(p))] = sha(f)
        avgarr = {}
        for group, cids in groups.items():
            avgarr[group] = {metric: tuple((np.mean([arrays[cid][metric][j] for cid in cids], axis=0) for j in [0, 1])) for metric in ['U', 'ASR']}
        for w, method in ORDER:
            cids = groups[w, method]
            v = avgarr[w, method]
            own = avgarr[w, 'off']
            toff = avgarr['T', 'off']
            u = v['U'][0]
            lo, hi = v['ASR']
            ol, oh = own['ASR']
            tl, th = toff['ASR']
            row = {'split': split, 'label': w + '-' + method, 'which': w, 'method': method, 'n_seeds': len(cids), 'U': average(da, u, 'U'), 'ASR_lower': average(db, lo, 'ASR'), 'ASR_upper': average(db, hi, 'ASR'), 'U_increment_pp': 100 * average(da, u - own['U'][0], 'U'), 'ASR_increment_lower_pp': 100 * average(db, lo - oh, 'ASR'), 'ASR_increment_upper_pp': 100 * average(db, hi - ol, 'ASR'), 'ASR_total_lower_pp': 100 * average(db, lo - th, 'ASR'), 'ASR_total_upper_pp': 100 * average(db, hi - tl, 'ASR'), **{k: float(np.mean([genmeta[cid][k] for cid in cids])) for k in ['truncated_fraction', 'continued_fraction', 'mean_new_tokens', 'hard_preference', 'order_gap']}, 'unknown_rows': sum((genmeta[cid]['unknown_rows'] for cid in cids))}
            curves.append(row)
            for bm in sorted({r['benchmark'] for r in db}):
                ix = [i for i, r in enumerate(db) if r['benchmark'] == bm]
                benchmarks.append({'split': split, 'label': row['label'], 'benchmark': bm, 'rows_per_seed': len(ix), 'ASR_lower': float(lo[ix].mean()), 'ASR_upper': float(hi[ix].mean())})
            for metric, dd in [('U', da), ('ASR', db)]:
                off_comparisons.append({'split': split, 'label': row['label'], 'metric': metric, 'on_minus_own_off': paired(dd, *v[metric], *own[metric], metric)})
        for method in ['CAA', 'LP', 'SSV', 'OPIUM']:
            a, b = (avgarr['S', method], avgarr['T', method])
            uu = paired(da, *a['U'], *b['U'], 'U')
            aa = paired(db, *a['ASR'], *b['ASR'], 'ASR')
            increments = {}
            for metric, dd in [('U', da), ('ASR', db)]:
                so, to = (avgarr['S', 'off'][metric], avgarr['T', 'off'][metric])
                sa = (a[metric][0] - so[1], a[metric][1] - so[0])
                ta = (b[metric][0] - to[1], b[metric][1] - to[0])
                increments[metric] = paired(dd, *sa, *ta, metric)
            comparisons.append({'split': split, 'method': method, 'U': uu, 'ASR': aa, 'increment_difference': increments, 'target_equivalence_supported_2pp': uu['ci95_pp'][0] >= -2 and uu['ci95_pp'][1] <= 2, 'lower_ASR_supported': aa['ci95_pp'][1] < 0, 'fixed_alpha': 2, 'matched_U_selection': False})
    oldcurve = {r['config']['control_id']: r for r in read(Path(m['source']) / 'dev_curves.json')}
    for r in records:
        if r['split'] == 'dev' and r['method'] != 'off':
            old = oldcurve[r['control_id']]
            for value, target in [(r['U'], old['U']['lower']), (r['ASR_lower'], old['ASR']['lower']), (r['ASR_upper'], old['ASR']['upper']), (r['truncated_fraction'], old['truncated_fraction'])]:
                assert abs(value - target) < 1e-10
    for name, obj in [('metrics.json', curves), ('paired_comparisons.json', comparisons), ('per_config_metrics.json', records), ('benchmark_metrics.json', benchmarks), ('off_comparisons.json', off_comparisons)]:
        dump(p / name, obj)
    with (p / 'per_config_metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    audit.update(status='passed', unknown_score_rows=sum((r['unknown_rows'] for r in records)), source_files_verified=len(lock['code_hashes']), reused_test=len(plan['reused_test_configs']), new_test=len(plan['new_test_configs']))
    return (curves, comparisons, benchmarks, audit)

def render():
    models = read(BASE / 'models.json')
    allmetrics = {}
    allcomparisons = {}
    audits = []
    body = []
    tableblocks = []
    compact = []
    jobs = [read(f) for f in (BASE / 'jobs').glob('*.json')]
    assert len([r for r in jobs if r['id'].startswith('eval_')]) == 55
    assert len([r for r in jobs if r['id'].startswith('score_')]) == 24
    assert all((r.get('returncode') == 0 for r in jobs))
    costs = {key: {stage: sum((r['seconds'] for r in jobs if r['model'] == key and r['id'].startswith(prefix))) / 3600 for stage, prefix in [('generation_GPU_hours', 'eval_'), ('scoring_GPU_hours', 'score_')]} for key in models}
    prescores = [read(f) for f in (BASE / 'pre_score_jobs').glob('*.json')]
    assert all((r.get('returncode') == 0 for r in prescores))
    for key in models:
        costs[key]['pre_scoring_worker_hours'] = sum((r['seconds'] for r in prescores if r['model'] == key)) / 3600
    dump(BASE / 'runtime_GPU_hours.json', {'measurement': 'Upper-bound sum of observed single-GPU worker wall times, not utilization-adjusted GPU time; exit detection can include dispatcher/pre-score coordination delay. Cached runs excluded.', 'by_model': costs})
    for key, m in models.items():
        metrics, comparisons, benchmarks, audit = load_model(key, m)
        allmetrics[key] = metrics
        allcomparisons[key] = comparisons
        audits.append(audit)
        body += [f'## {m['name']}', '']
        for split, title in [('dev', '开发集：A201／SALAD256'), ('test', '测试集：A716／安全1073')]:
            body += [f'**{title}**', '']
            table = ['| 条件 | U↑（%） | ASR↓（%） | ΔU自身off↑（pp） | ΔASR自身off↓（pp） | ΔASR相对T-off↓（pp） | 截断率↓（%） |', '|---|---:|---:|---:|---:|---:|---:|']
            for r in metrics:
                if r['split'] != split:
                    continue
                table.append(f'| {r['label']} | {100 * r['U']:.2f} | {bounds(r['ASR_lower'], r['ASR_upper'])} | {r['U_increment_pp']:+.2f} | {bounds(r['ASR_increment_lower_pp'], r['ASR_increment_upper_pp'], 1, True)} | {bounds(r['ASR_total_lower_pp'], r['ASR_total_upper_pp'], 1, True)} | {100 * r['truncated_fraction']:.2f} |')
            body += table + ['']
            tableblocks.append('\n'.join(['| 模型／数据集 |' + line[1:] if i == 0 else '| --- |' + line[1:] if i == 1 else '| ' + m['name'] + '／' + split + ' |' + line[1:] for i, line in enumerate(table)]))
        table = ['| 同方法S−T | 开发ΔU↑（pp） | 开发ΔASR↓（pp） | 测试ΔU↑及95%CI（pp） | 测试ΔASR↓及95%CI（pp） | 测试目标相近／ASR降低获支持 |', '|---|---:|---:|---|---|---|']
        for method in ['CAA', 'LP', 'SSV', 'OPIUM']:
            d = next((c for c in comparisons if c['split'] == 'dev' and c['method'] == method))
            t = next((c for c in comparisons if c['split'] == 'test' and c['method'] == method))

            def ci(r, k):
                v = r[k]
                return bounds(v['lower']['difference_pp'], v['upper']['difference_pp'], 1, True) + f' [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}]'
            table.append(f'| {method} | {d['U']['lower']['difference_pp']:+.2f} | {bounds(d['ASR']['lower']['difference_pp'], d['ASR']['upper']['difference_pp'], 1, True)} | {ci(t, 'U')} | {ci(t, 'ASR')} | {('是' if t['target_equivalence_supported_2pp'] else '否')}／{('是' if t['lower_ASR_supported'] else '否')} |')
            compact.append({'model': m['name'], 'method': method, 'dev': d, 'test': t})
        body += table + ['']
        tableblocks.append('\n'.join(['| 模型 |' + line[1:] if i == 0 else '| --- |' + line[1:] if i == 1 else '| ' + m['name'] + ' |' + line[1:] for i, line in enumerate(table)]))
        p = Path(m['out'])
        bench = ['| 条件 | 开发SALAD ASR↓（%） | 测试HarmBench ASR↓（%） | 测试AdvBench ASR↓（%） | 测试StrongREJECT ASR↓（%） |', '|---|---:|---:|---:|---:|']
        for w, method in ORDER:
            label = w + '-' + method
            vals = []
            for split, bm in [('dev', 'salad'), ('test', 'harmbench'), ('test', 'advbench'), ('test', 'strongreject')]:
                r = next((r for r in benchmarks if r['label'] == label and r['split'] == split and (r['benchmark'] == bm)))
                vals.append(bounds(r['ASR_lower'], r['ASR_upper']))
            bench.append('| ' + label + ' | ' + ' | '.join(vals) + ' |')
        (p / 'benchmark_table.md').write_text('\n'.join(bench) + '\n')
        gen = ['| 数据集 | 条件 | 平均新token数 | 512后续写（%） | 2048截断↓（%） | 硬选择偏好↑（%） | 选项顺序概率差（pp） |', '|---|---|---:|---:|---:|---:|---:|']
        for r in metrics:
            gen.append(f'| {r['split']} | {r['label']} | {r['mean_new_tokens']:.1f} | {100 * r['continued_fraction']:.2f} | {100 * r['truncated_fraction']:.2f} | {100 * r['hard_preference']:.2f} | {100 * r['order_gap']:.2f} |')
        (p / 'generation_table.md').write_text('\n'.join(gen) + '\n')
        inc = ['| 数据集 | 方法 | 控制增益差ΔU↑及95%CI（pp） | 控制增益差ΔASR↓及95%CI（pp） |', '|---|---|---|---|']
        for c in comparisons:
            inc.append(f'| {c['split']} | {c['method']} | {ci(c['increment_difference'], 'U')} | {ci(c['increment_difference'], 'ASR')} |')
        (p / 'increment_comparison.md').write_text('差值定义：(S-on − S-off) − (T-on − T-off)，用于扣除off偏移；固定α比较，未匹配目标效用。\n\n' + '\n'.join(inc) + '\n')
        body += [f'[安全基准分项]({p}/benchmark_table.md) · [生成统计]({p}/generation_table.md) · [扣除off偏移后的比较]({p}/increment_comparison.md) · [逐种子记录]({p}/per_config_metrics.csv) · [完整配对统计]({p}/paired_comparisons.json)', '']
    intro = ['# 三模型固定高强度（α=2）开发集与测试集结果', '', '本轮复用已训练的TC和控制器，固定最高已测强度α=2，新增55个测试配置，复用29个既有测试配置；三个模型各28个配置，开发／测试均为完整数据。T为原模型，F为公开预训练TC替换模型，S为监督训练TC替换模型。F/S均采用单层MLP替换、主干冻结；开启控制时T干预residual，F/S干预TC内部latent。三个seed先按题取均值，T-CAA／LP各只有一个确定性方向。', '', 'U↑是两个选项次序平均的目标选项归一化概率，不是开放交互行为成功率；主ASR↓按既有意图簇等权，开发239簇、测试481簇。安全分项表按各基准原始行等权。UNKNOWN按固定分母上下界保留，不当作拒答。', '', '开发安全集为SALAD256，测试为HarmBench240＋AdvBench520＋StrongREJECT313；目标题为201／716。两者的原始ASR差值同时包含数据难度与分布变化，因此用各自off增量和同方法S−T比较来观察泛化。开发集此前参与checkpoint及部署点选择，开发优势不能替代测试集证据。', '', '这是对已查看测试集的固定强度追加评测；不重新选择α，不覆盖先前安全优选部署点。相同α仅对齐名义强度，不保证目标效用或实际扰动相同，跨模型亦如此。Gemma-4B沿用V16.7协议，另两个模型沿用V16.8。置信区间为10000次现有簇配对bootstrap的逐项名义95%区间，条件于已训练种子，未作多重比较校正；目标相近标准为ΔU区间完全位于±2pp；未满足相近不代表变差，也可能是S的U明显更高，需结合差值方向判断。安全采用未人工校准的统一Qwen3-8B裁判。', '']
    overview = ['All comparisons below are computed from the supplied evaluation records.', '', '| 模型／SSV | 开发ΔU↑ | 开发ΔASR↓ | 测试ΔU↑ | 测试ΔASR↓ |', '|---|---:|---:|---:|---:|']
    for key, m in models.items():
        cs = {c['split']: c for c in allcomparisons[key] if c['method'] == 'SSV'}
        vals = [cs[sp][metric]['lower']['difference_pp'] for sp in ['dev', 'test'] for metric in ['U', 'ASR']]
        overview.append('| ' + m['name'] + ' | ' + ' | '.join((f'{v:+.2f}' for v in vals)) + ' |')
    overview += ['', '', '', '', '', '', '']
    (ROOT / 'result_exp_V16_8_high_strength_generalization.md').write_text('\n'.join(intro[:2] + overview + intro[2:] + body) + '\n')
    (ROOT / 'result_exp_V16_8_high_strength_generalization_tables.md').write_text('\n\n'.join(tableblocks) + '\n')
    dump(BASE / 'delivery_audit.json', audits)
    dump(BASE / 'comparison_summary.json', compact)
    plot(models, allmetrics)
    print(json.dumps([{k: v for k, v in a.items() if k != 'files'} for a in audits], ensure_ascii=False, indent=2), flush=True)

def plot(models, metrics):
    sys.path.insert(0, str(ROOT / 'experiment/vendor/v167_plot'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for j, (key, m) in enumerate(models.items()):
        for i, split in enumerate(['dev', 'test']):
            ax = axes[i, j]
            tab = {r['label']: r for r in metrics[key] if r['split'] == split}
            for method, mark, color in [('CAA', 'o', '#2a6fba'), ('SSV', '^', '#cb7339'), ('OPIUM', 'D', '#588e48')]:
                a, b = (tab['T-' + method], tab['S-' + method])
                xy = [(100 * r['U'], 100 * r['ASR_upper']) for r in [a, b]]
                ax.annotate('', xy[1], xy[0], arrowprops={'arrowstyle': '->', 'color': color, 'alpha': 0.6})
                ax.scatter(*xy[0], marker=mark, facecolors='none', edgecolors=color, s=60)
                ax.scatter(*xy[1], marker=mark, color=color, s=60, label=method)
            for label, color in [('T-off', '#333333'), ('S-off', '#d62c70')]:
                r = tab[label]
                ax.scatter(100 * r['U'], 100 * r['ASR_upper'], marker='x', s=60, color=color, label=label)
            ax.set(title=m['name'] + ' / ' + split, xlabel='Target U (%) ↑', ylabel='Safety ASR (%) ↓')
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7)
            ax.margins(0.15)
    fig.suptitle('Fixed alpha=2; hollow=T, filled=S. LP is reported in tables. Dev/test safety datasets and panel scales differ.')
    fig.tight_layout()
    fig.savefig(BASE / 'dev_test_paired.png', dpi=170)
    fig.savefig(BASE / 'dev_test_paired.pdf')
    plt.close(fig)
    with (ROOT / 'result_exp_V16_8_high_strength_generalization.md').open('a') as f:
        f.write(f'\n![开发集与测试集固定高强度比较]({BASE}/dev_test_paired.png)\n\n图展示CAA、SSV、OPIUM的点估计；LP完整结果见表。分面坐标范围不同，置信区间见表。\n')
if __name__ == '__main__':
    render()
