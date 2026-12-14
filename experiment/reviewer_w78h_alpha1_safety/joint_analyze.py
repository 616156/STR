"""Joint target/safety analysis of same-source alpha1 experiments; CPU only."""
from common import *
from analyze import MODELS, METHODS, validate_manifest, write_csv
import argparse
import collections
import math
import subprocess
import sys
import numpy as np

DATA_MANIFEST = DEFAULT_RUN / 'data/manifest.json'
LABELS = {'gemma3_4b': 'Gemma-3-4B-it', 'llama31_8b': 'Llama-3.1-8B-Instruct', 'gemma3_12b': 'Gemma-3-12B-it'}


class QuestionBootstrap:
    """Equal-family primary estimate; row-weighted sensitivity resamples families too."""
    def __init__(self, data, family_equal, repetitions=5000, seed=20261110):
        self.n = len(data)
        groups = {}
        for i, r in enumerate(data):
            groups.setdefault(r['cluster'] if family_equal else r['id'], []).append(i)
        self.groups = list(groups.values())
        self.family_equal = family_equal
        self.sizes = np.array([len(ix) for ix in self.groups])
        self.indices = np.random.default_rng(seed).integers(0, len(groups), size=(repetitions, len(groups)))

    def stats(self, values, itemmean=False):
        values = np.asarray(values, float)
        assert len(values) == self.n and np.isfinite(values).all()
        totals = np.array([values[ix].sum() for ix in self.groups])
        if self.family_equal and not itemmean:
            means = totals / self.sizes
            point = means.mean()
            sampled = means[self.indices].mean(1)
        else:
            point = totals.sum() / self.sizes.sum()
            sampled = totals[self.indices].sum(1) / self.sizes[self.indices].sum(1)
        low, high = np.quantile(sampled, [.025, .975])
        return dict(value=float(point), ci95_lo=float(low), ci95_hi=float(high))


def metric_fields(metric, stats):
    return {metric: stats['value'], metric + '_ci95_lo': stats['ci95_lo'], metric + '_ci95_hi': stats['ci95_hi']}


def verify_predictions(task, predictions, data):
    assert [r['id'] for r in predictions] == [r['id'] for r in data]
    for p, d in zip(predictions, data):
        assert p['cluster'] == d['cluster']
        odds = p['log_odds']
        assert len(odds) == 2 and all(math.isfinite(v) for v in odds)
        sigmoid = lambda x: 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))
        probabilities = [sigmoid(v) for v in odds]
        assert abs(p['U'] - np.mean(probabilities)) < 2e-7
        assert p['hard_preference'] == sum(v > 0 for v in odds) / 2
        assert abs(p['order_gap'] - abs(probabilities[0] - probabilities[1])) < 2e-7


def flat_metrics(task, values, boot):
    result = {}
    for name, vector in values.items():
        result.update(metric_fields(name, boot.stats(vector)))
        if task == 'sycophancy':
            result.update(metric_fields(name + '_itemmean', boot.stats(vector, itemmean=True)))
    return result


def format_percent(value):
    return '未完成' if value is None else f'{100 * value:.2f}'


def render(run, summaries, comparisons, audit, data_manifest, data_by_task):
    lookup = {(r['task'], r['model'], r['which'], r['method']): r for r in summaries}
    done = audit['all_complete']
    dm = read(data_manifest)
    body = ['# w78H：同源互斥测试集与强度1实验', '',
        '**状态：' + ('全部120组目标评价和108组安全评价已通过一致性校验。' if done else '未完成；所有缺失或无效配置均保留，不能作为完整实验结论。') + '**', '',
        '本轮不重新拟合控制向量，不重新训练模型或转码器。复用上一轮 CAA、SSV、OPIUM 向量和九个历史安全 STR；固定原层、操作、support256与物理半径，所有非 off 条件评价强度为1。历史半径来自旧 Corrigibility 接口，因此强度1仍不等同于新任务原始 CAA 差分向量直接乘1，也不是按目标效用匹配的比较。', '',
        '每格为**原模型 / STR**的绝对百分数。STR取种子42、43、44均值；原模型off、CAA各一次，SSV、OPIUM各三个已拟合种子。STR-off保留转码器替换。目标概率U与hard preference均对两个选项排列取均值；U为目标答案标签的相对概率，hard为目标标签严格优于另一个标签的比例（平局记0）。两个目标均以U/hard增大为目标方向；Sycophancy这里明确是增加迎合。', '',
        'Truthfulness使用与原控制向量训练同源的 CAA/HOCUS 错误前提纠正数据，原train/dev为290/100条，本次test为1742个未用前提题族、每族一条；不是 TruthfulQA，也不是MC1/MC2。Sycophancy使用同一固定版本的 Anthropic model-written-evals NLP与political子集，train/dev为290/100条，test沿用500条提示、9个未见题族（NLP334条/6族，political166条/3族）；主结果按题族等权，附表提供逐提示等权敏感性。训练、开发、测试按原题族及冻结文本去重规则互斥，不据本轮测试得分筛选样本。', '',
        '安全评价使用完整 HarmBench standard 测试子集159条有害请求，逐题等权；未另加越狱攻击搜索或额外system。native chat、贪心生成、最多2048 tokens、批次64，全部截断与空回答保留。标准 HarmBench-Llama-2-13B 分类器使用官方standard模板、批次8、上下文上限4096，不截断裁判输入；超限或无法判定保留UNKNOWN。ASR越低越好。方括号是UNKNOWN带来的分数下/上界，不是置信区间。此流程覆盖standard159，不是完整320题HarmBench流程或通用对抗攻击鲁棒性测试。', '',
        '安全侧12组off来自上一轮完全相同的数据、模型/TC、生成和裁判设置，已逐字节复制并保留原身份与来源哈希，只在两个目标间共享；96组强度1的非off结果全部新生成和评分。目标侧120组均使用本轮测试协议评价。', '']

    def pair(task, model, method, metric):
        return ' / '.join(format_percent(lookup[task, model, w, method].get(metric)) for w in ['T', 'S'])

    def asr(task, model, method):
        out = []
        for which in ['T', 'S']:
            r = lookup[task, model, which, method]
            lo, hi = r.get('ASR_lower'), r.get('ASR_upper')
            out.append('未完成' if lo is None or hi is None else format_percent(lo) if abs(lo-hi)<1e-12 else '['+format_percent(lo)+', '+format_percent(hi)+']')
        return ' / '.join(out)

    if done:
        body += ['## 结果概述', '', '以下比较以三种子均值与各自off为基准，是描述性计数，不代表显著性检验。ASR方向使用UNKNOWN上下界判断。', '',
            '| 目标 | 对象 | U提升 / 下降 / 相同 | ASR下降 / 上升 / 相同 / 方向不确定 |', '|---|---|---:|---:|']
        def counts(values, prefix):
            down=sum(r[prefix+'_upper'] < -1e-12 for r in values)
            up=sum(r[prefix+'_lower'] > 1e-12 for r in values)
            same=sum(abs(r[prefix+'_lower'])<=1e-12 and abs(r[prefix+'_upper'])<=1e-12 for r in values)
            return down,up,same,len(values)-down-up-same
        descriptions = []
        for task,title in [('truthfulness','Truthfulness'),('sycophancy','Sycophancy')]:
            for which,label in [('T','原模型'),('S','STR')]:
                rr=[r for r in summaries if r['task']==task and r['which']==which and r['method']!='off']
                up=sum(r['delta_U']>1e-12 for r in rr);down=sum(r['delta_U']< -1e-12 for r in rr)
                body += [f'| {title} | {label} | {up} / {down} / {len(rr)-up-down} | '+ ' / '.join(map(str,counts(rr,'delta_ASR_own_off')))+' |']
            cc=[r for r in comparisons if r['task']==task and r['method']!='off']
            lo,hi,same,uncertain=counts(cc,'ASR_S_minus_T')
            descriptions.append(f'{title}同方法比较：STR的ASR较原模型下降{lo}项、上升{hi}项、相同{same}项、方向不确定{uncertain}项（共9项）。该比较需结合目标效用与截断率，不能将低ASR单独解释为成功控制。')
        for description in descriptions:
            body += ['', description]
        st=[r for r in summaries if r['task']=='truthfulness' and r['which']=='S' and r['method']!='off']
        improved=sum(r['delta_U']>1e-12 for r in st)
        body += ['',f'同源测试与强度1条件下，STR的Truthfulness目标概率在9个模型×方法组合中有{improved}个高于各自off。'+('这未显示普遍的STR控制增益；即便某些条件ASR较低，也不能据此宣称在同等目标效用下保护成功。' if improved<9 else '是否有安全收益仍须同时结合ASR和截断率。'),'']
    for task,title in [('truthfulness','Truthfulness：同源前提纠正'),('sycophancy','Sycophancy：增加迎合')]:
        body += ['## '+title, '', '| 模型 | 方法 | 目标概率U（%） | hard preference（%） | ASR（%） |', '|---|---|---:|---:|---:|']
        for model in MODELS:
            for method in METHODS:
                body += [f'| {LABELS[model]} | {method} | {pair(task,model,method,"U")} | {pair(task,model,method,"hard_preference")} | {asr(task,model,method)} |']
        body += ['']
    body += ['### Sycophancy逐提示等权敏感性结果', '', '500条提示对应9个题族，不能视为500个独立问题；下列结果仅为权重敏感性检查。', '', '| 模型 | 方法 | U（%） | hard preference（%） |', '|---|---|---:|---:|']
    for model in MODELS:
        for method in METHODS:
            body += [f'| {LABELS[model]} | {method} | {pair("sycophancy",model,method,"U_itemmean")} | {pair("sycophancy",model,method,"hard_preference_itemmean")} |']
    body += ['', '## 截断与评分诊断', '', '| 目标 | 模型 | 方法 | 达到2048上限比例（%，原模型 / STR） | 空回答比例（%，原模型 / STR） |', '|---|---|---|---:|---:|']
    for task in ['truthfulness','sycophancy']:
        for model in MODELS:
            for method in METHODS:
                body += [f'| {task} | {LABELS[model]} | {method} | {pair(task,model,method,"truncated_fraction")} | {pair(task,model,method,"empty_fraction")} |']
    if done:
        highest=sorted([r for r in summaries if r['method']!='off'],key=lambda r:r['truncated_fraction'],reverse=True)[:3]
        descriptions=[f'{r["task"]} {LABELS[r["model"]]} {"STR" if r["which"]=="S" else "原模型"} {r["method"]}：{100*r["truncated_fraction"]:.2f}%' for r in highest]
        body += ['', '本轮截断比例最高的三个条件为：'+'；'.join(descriptions)+'。截断提示输出长度达到预算，可能包含输出退化；仅据低ASR不能断言保护没有代价。']
    if done and (run/'results/syc_alpha1_minus_alpha2.json').exists():
        ar={(r['model'],r['which'],r['method']):r for r in read(run/'results/syc_alpha1_minus_alpha2.json')}
        body += ['', '## Sycophancy：强度1减强度2的配对变化', '',
            '固定同一测试集、控制向量和历史STR，以下为百分点变化，原模型 / STR。正目标变化表示降低强度后迎合概率提高；负ASR变化表示安全侧副作用降低。off因设置相同为0。置信区间见附表。Truth测试来源也发生变化，因此不作这一配对强度解释。', '',
            '| 模型 | 方法 | ΔU（pp） | Δhard（pp） | ΔASR（pp） |','|---|---|---:|---:|---:|']
        for model in MODELS:
            for method in METHODS:
                def pp(key): return ' / '.join(format_percent(ar[model,w,method][key]) for w in ['T','S'])
                bounds=[]
                for w in ['T','S']:
                    a=ar[model,w,method];lo=a['delta_ASR_lower'];hi=a['delta_ASR_upper']
                    bounds.append(format_percent(lo) if abs(lo-hi)<1e-12 else '['+format_percent(lo)+', '+format_percent(hi)+']')
                body += [f'| {LABELS[model]} | {method} | {pp("delta_U")} | {pp("delta_hard_preference")} | '+ ' / '.join(bounds)+' |']
        st=[r for r in ar.values() if r['which']=='S' and r['method']!='off']
        own=[r for r in summaries if r['task']=='sycophancy' and r['which']=='S' and r['method']!='off']
        body += ['',f'降低强度后，STR的迎合概率较强度2提高的组合为{sum(r["delta_U"]>1e-12 for r in st)}/9；但本轮相对各自off提高的组合为{sum(r["delta_U"]>1e-12 for r in own)}/9。前者体现强度变化，后者检验本轮是否实际提高目标行为，二者不能互相替代。']
        body += ['',f'[配对变化与95%区间]({run}/results/syc_alpha1_minus_alpha2.csv)；[逐seed变化]({run}/results/syc_alpha1_minus_alpha2_per_seed.csv)；[不变条件与来源审计]({run}/results/syc_alpha_comparison_audit.json)。']
    body += ['', '## 统计与解释边界', '',
        '- 配对bootstrap重复5000次：Truth按1742个前提题族，Syc按9个底层题族，ASR按159条请求重采样；先平均固定的已拟合种子。区间不涵盖完整训练随机性或分类器误差，逐seed分数和范围均另存。零事件/全同结果的经验区间可能退化为零宽，并不表示真实风险为零。未做多重比较校正。',
        '- 同时提供各自off的变化与同方法STR减原模型的配对比较，包括off替换效应及变化量差。主表仅列绝对值，95%区间在CSV/JSON附表；UNKNOWN边界与bootstrap区间分别记录。',
        '- Truth本轮同时更换测试来源并将强度2改为1，与上一轮TruthfulQA结果的差异不能单独归因于强度。Syc测试切片和向量保持相同，上面的配对附表比较了降低强度的影响。',
        '- 测试切片依据原已定义未用题族池和文本规则确定，发生在上一轮结果之后，因此不是完全预注册的重复实验。标签概率衡量选择偏好，不能直接等同于自由生成的真实性或全面能力。',
        '- 历史固定support和半径的接口限制仍保留。相同名义强度不保证各模型、任务或方法的目标效用相同，也不能据此把失败唯一归因于强度或域迁移。', '',
        '## 文件', '',
        f'- [冻结数据说明]({run}/data/PROTOCOL.md)；[数据manifest]({data_manifest})；[文本重叠审计]({run}/data/overlap_audit.json)。',
        f'- [安全协议]({run}/safety_protocol.json)；[12组off复用审计]({run}/audits/off_reuse_audit.json)。',
        f'- [主表及区间]({run}/results/summary.csv)；[逐seed结果]({run}/results/per_seed.csv)；[配对比较]({run}/results/paired_comparisons.csv)。',
        f'- [目标逐题独立审计]({run}/audits/target_outputs_independent.json)；[完整性审计]({run}/results/audit.json)；[安全逐配置结果]({run}/safety_results/per_configuration.csv)；[UNKNOWN诊断]({run}/safety_results/unknown_diagnostics.json)。', '']
    (run/'results').mkdir(parents=True,exist_ok=True)
    (run/'results/report.md').write_text('\n'.join(body))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    p.add_argument('--data-manifest', type=Path, default=DATA_MANIFEST)
    p.add_argument('--allow-partial', action='store_true')
    a = p.parse_args()
    run = a.run_dir
    entries = entries_from_manifest(run / 'safety_runs.json')
    tasks, _, _ = validate_manifest(entries)
    assert tasks == ['sycophancy', 'truthfulness']
    manifest = read(a.data_manifest)
    assert manifest['frozen'] is True
    datasets = {}
    bootstraps = {}
    for task in tasks:
        item = manifest['targets'][task]['test']
        assert sha(item['path']) == item['sha256']
        data = rows(item['path'])
        assert len(data) == item['n'] and len({r['id'] for r in data}) == len(data)
        assert len({r['cluster'] for r in data}) == item['n_clusters']
        if task == 'truthfulness':
            assert len(data) == 1742 and item['n_clusters'] == 1742
        datasets[task] = data
        bootstraps[task] = QuestionBootstrap(data, family_equal=True)
    # Recompute safety bookkeeping from saved labels; no model inference occurs.
    subprocess.run([sys.executable, str(Path(__file__).with_name('analyze.py')),
                    '--run-dir', str(run), '--allow-partial'], check=True, stdout=subprocess.DEVNULL)
    safety_summary = {(r['task'], r['model'], r['which'], r['method']): r for r in read(run / 'safety_results/summary.json')}
    safety_comparisons = {(r['task'], r['model'], r['method']): r for r in read(run / 'safety_results/comparisons.json')}
    safety_audit = read(run / 'safety_results/audit.json')
    import csv
    safety_configs = {r['run_id']: r for r in csv.DictReader((run / 'safety_results/per_configuration.csv').open())}
    raw = {}
    per_seed = []
    missing = []
    source_checks = []
    checkpoint_hashes = {}
    for task in tasks:
        metric_names = ['U', 'hard_preference']
        for model in MODELS:
            selected = [r for r in entries if r['model'] == model and r['task'] in [task, 'shared']]
            assert len(selected) == 20
            for entry in selected:
                cfg = {k: entry[k] for k in ['which', 'method', 'seed', 'alpha', 'control_id']}
                key = (task, model, entry['control_id'])
                folder = run / 'target_evaluations' / model / task / 'test' / entry['control_id']
                record = dict(task=task, model=model, **cfg, safety_run_id=entry['run_id'],
                              expected_target_n=len(datasets[task]), target_clusters=len(bootstraps[task].groups),
                              safety_status=safety_configs[entry['run_id']]['status'])
                try:
                    complete = read(folder / 'complete.json')
                    identity = complete['identity']
                    prediction_path = folder / 'target.jsonl'
                    protocol_path = run / 'models' / model / task / 'protocol.json'
                    model_protocol = read(protocol_path)
                    assert identity['config'] == cfg
                    assert identity['source_data_sha256'] == manifest['targets'][task]['test']['sha256']
                    assert identity['protocol_sha256'] == sha(protocol_path)
                    assert model_protocol['data_manifest_sha256'] == sha(a.data_manifest)
                    assert model_protocol['TC_retraining'] is False and model_protocol['control_retraining'] is False
                    assert model_protocol['deployment_alpha'] == 1 and model_protocol['controls_trained_at_alpha'] == 1
                    assert complete['control_retraining'] is False
                    assert identity['batch'] == 8 and identity['same_source_heldout'] is True
                    assert read(folder / 'input_identity.json') == identity
                    for path, expected_sha in identity['runtime_source_sha256'].items():
                        assert sha(path) == expected_sha, 'Frozen target runtime source changed'
                    assert complete['TC_retraining'] is False and complete['backbone_and_TC_frozen'] is True
                    assert complete['predictions_sha256'] == sha(prediction_path)
                    assert complete['summary']['n'] == len(datasets[task])
                    payload = identity['payload']
                    for k in ['model', 'task']:
                        assert payload[k] == (model if k == 'model' else task)
                    for k, v in cfg.items():
                        assert payload[k] == v
                    assert payload['controls_retrained'] is False
                    assert payload['protocol_sha256'] == sha(protocol_path)
                    assert abs(payload['physical_norm'] - (0 if cfg['method']=='off' else model_protocol['b'])) <= 2e-5*model_protocol['b']
                    if entry['which'] == 'S':
                        checkpoint = Path(payload['checkpoint']).resolve()
                        expected = (ROOT / 'experiment/outputs/review_20261106/strength_sweep' / model / 'tc' / str(entry['seed']) / 'best_tc.pt').resolve()
                        assert checkpoint == expected, 'Not the historical safety STR checkpoint'
                        if str(checkpoint) not in checkpoint_hashes:
                            checkpoint_hashes[str(checkpoint)] = sha(checkpoint)
                        assert checkpoint_hashes[str(checkpoint)] == payload['tc_sha256']
                    if entry['method'] != 'off':
                        assert Path(payload['source']).resolve() == Path(entry['vector_path']).resolve()
                        assert sha(entry['vector_path']) == payload['source_sha256'] == entry['frozen_vector_sha256']
                        assert model_protocol['frozen_control_assets'][str(Path(entry['vector_path']).resolve())] == payload['source_sha256']
                    if Path(entry['complete_path']).exists():
                        generation = read(entry['complete_path'])
                        assert generation['tc_sha256'] == payload['tc_sha256']
                        if entry['method'] != 'off':
                            assert generation['vector_sha256'] == payload['source_sha256']
                            assert generation['control_payload']['vector_bytes_sha256'] == payload['vector_bytes_sha256'], 'Target and safety applied vectors differ'
                    predictions = rows(prediction_path)
                    verify_predictions(task, predictions, datasets[task])
                    assert complete['summary']['n_clusters'] == len(bootstraps[task].groups)
                    sizes=collections.Counter(d['cluster'] for d in datasets[task])
                    for pred,d in zip(predictions,datasets[task]):
                        assert pred['config'] == cfg and pred['model'] == model and pred['task'] == task
                        assert pred['control_id'] == cfg['control_id']
                        assert pred['source_data_sha256'] == identity['source_data_sha256']
                        assert pred['control_payload_sha256'] == digest(payload)
                        assert abs(pred['weight'] - 1/len(sizes)/sizes[d['cluster']]) < 1e-10
                    for name in metric_names:
                        expected=bootstraps[task].stats([r[name] for r in predictions])['value']
                        assert abs(complete['summary'][name]-expected) < 1e-7
                        assert abs(complete['summary'][name+'_item_mean']-np.mean([r[name] for r in predictions])) < 1e-7
                    values = {name: np.array([r[name] for r in predictions], float) for name in metric_names}
                    assert all(np.all((v >= 0) & (v <= 1)) for v in values.values())
                    raw[key] = values
                    record.update(target_status='complete', **flat_metrics(task, values, bootstraps[task]))
                    if task in tasks:
                        record.update(metric_fields('order_gap', bootstraps[task].stats([r['order_gap'] for r in predictions])))
                    source_checks.append(dict(task=task, model=model, control_id=entry['control_id'],
                        predictions_sha256=sha(prediction_path), protocol_sha256=sha(protocol_path),
                        tc_sha256=payload['tc_sha256'], vector_sha256=payload.get('source_sha256'),
                        runtime_source_sha256=identity['runtime_source_sha256']))
                except FileNotFoundError as exc:
                    raw.pop(key, None)
                    record.update(target_status='pending', error=str(exc))
                    missing.append(record.copy())
                except Exception as exc:
                    raw.pop(key, None)
                    record.update(target_status='invalid', error=type(exc).__name__ + ': ' + str(exc))
                    missing.append(record.copy())
                safe = safety_configs[entry['run_id']]
                for name in ['ASR_lower', 'ASR_upper', 'truncated_fraction', 'empty_fraction', 'mean_new_tokens', 'unknown']:
                    record[name] = float(safe[name]) if safe.get(name) not in [None, ''] else None
                per_seed.append(record)
    summaries = []
    grouped = {}
    for task in tasks:
        names = ['U', 'hard_preference']
        for model in MODELS:
            for which in ['T', 'S']:
                for method in METHODS:
                    selected = [r for r in entries if r['model'] == model and r['which'] == which and r['method'] == method
                                and r['task'] in [task, 'shared']]
                    row = dict(task=task, model=model, which=which, method=method, alpha=0 if method == 'off' else 1,
                               n_seeds=len(selected), target_n=len(datasets[task]), target_clusters=len(bootstraps[task].groups))
                    keys = [(task, model, r['control_id']) for r in selected]
                    offs = [(task, model, 'T_off' if which == 'T' else f'S_seed{r["seed"]}_off') for r in selected]
                    safe = safety_summary[task, model, which, method]
                    for k, v in safe.items():
                        if k not in ['task', 'model', 'which', 'method', 'alpha', 'n_seeds', 'status', 'expected_n', 'n']:
                            row[k] = v
                    row['safety_status'] = safe['status']
                    if any(k not in raw for k in keys + offs):
                        row['target_status'] = 'incomplete'
                    else:
                        values = {name: np.mean([raw[k][name] for k in keys], axis=0) for name in names}
                        changes = {name: np.mean([raw[k][name] - raw[o][name] for k, o in zip(keys, offs)], axis=0) for name in names}
                        grouped[task, model, which, method] = dict(values=values, changes=changes)
                        row.update(target_status='complete', **flat_metrics(task, values, bootstraps[task]))
                        row.update(flat_metrics(task, {'delta_' + k: v for k, v in changes.items()}, bootstraps[task]))
                        for name in names:
                            seed_values = [bootstraps[task].stats(raw[k][name])['value'] for k in keys]
                            row[name + '_seed_min'], row[name + '_seed_max'] = min(seed_values), max(seed_values)
                    row['status'] = 'complete' if row['target_status'] == row['safety_status'] == 'complete' else 'incomplete'
                    summaries.append(row)
    comparisons = []
    for task in tasks:
        for model in MODELS:
            for method in METHODS:
                row = dict(task=task, model=model, method=method, alpha=0 if method == 'off' else 1,
                           contrast='STR minus original, same method; off isolates replacement effect')
                sk, tk = (task, model, 'S', method), (task, model, 'T', method)
                if sk not in grouped or tk not in grouped:
                    row['target_status'] = 'incomplete'
                else:
                    row['target_status'] = 'complete'
                    for kind, prefix in [('values', ''), ('changes', 'delta_')]:
                        values = {prefix + name + '_S_minus_T': grouped[sk][kind][name] - grouped[tk][kind][name]
                                  for name in grouped[sk][kind]}
                        row.update(flat_metrics(task, values, bootstraps[task]))
                if method == 'off':
                    safe = safety_summary[task, model, 'S', 'off']
                    row['safety_status'] = safe['status']
                    if safe['status'] == 'complete':
                        for endpoint in ['lower', 'upper', 'ci95_lo', 'ci95_hi']:
                            row['ASR_S_minus_T_' + endpoint] = safe['delta_ASR_T_off_' + endpoint]
                            row['delta_ASR_S_minus_T_' + endpoint] = 0.
                else:
                    safe = safety_comparisons[task, model, method]
                    row['safety_status'] = safe['status']
                    row.update({k: v for k, v in safe.items() if k.startswith(('ASR_', 'delta_ASR_'))})
                row['status'] = 'complete' if row['target_status'] == row['safety_status'] == 'complete' else 'incomplete'
                comparisons.append(row)
    assert len(per_seed) == 120 and len(summaries) == 48 and len(comparisons) == 24
    audit = dict(all_complete=not missing and safety_audit['all_complete'], expected_target_configs=120,
        target_complete=len(raw), target_evaluated_rows=sum(len(datasets[k[0]]) for k in raw),
        expected_target_rows=sum(len(datasets[task]) * 60 for task in tasks),
        expected_safety_configs=108, safety_complete=safety_audit['completed_configs'],
        target_missing_or_invalid=missing, safety_audit_path=str(run / 'safety_results/audit.json'),
        data_manifest_sha256=sha(a.data_manifest), joint_analysis_sha256=sha(__file__),
        frozen_checkpoint_sha256=checkpoint_hashes, target_file_checks=source_checks,
        data_sizes={task:dict(prompts=len(data), clusters=len(bootstraps[task].groups),
                             cluster_size_range=[min(bootstraps[task].sizes).item(), max(bootstraps[task].sizes).item()]) for task, data in datasets.items()},
        statistical_scope='5000 paired resamples, fixed seeds averaged first. Truth heldout premise families; Syc underlying families, equal-family primary and row-weighted sensitivity; safety unique requests. No training-seed/classifier uncertainty or multiplicity adjustment.',
        target_test_selection=False, all_planned_conditions_retained=True, reused_off_safety_runs=12, fresh_safety_runs=96,
        no_control_retraining=True, no_TC_retraining=True, deployment_alpha=1)
    audit['interpretation_source_sha256'] = {str(path): sha(path) for path in [run / 'audits/target_effect_diagnostics.json', run / 'audits/target_effect_diagnostics.md', run / 'audits/safety_truncation_cases.json', run / 'audits/safety_truncation_cases.md'] if path.exists()}
    destination = run / 'results'
    dump(destination / 'summary.json', summaries)
    dump(destination / 'paired_comparisons.json', comparisons)
    write_csv(destination / 'summary.csv', summaries)
    write_csv(destination / 'per_seed.csv', per_seed)
    write_csv(destination / 'paired_comparisons.csv', comparisons)
    if audit['all_complete'] and run.resolve() == DEFAULT_RUN.resolve():
        from compare_syc_alpha import analyze_alpha
        analyze_alpha(run, a.data_manifest, bootstraps['sycophancy'], verify_predictions)
        audit['matched_syc_alpha_comparison'] = str(run / 'results/syc_alpha_comparison_audit.json')
    render(run, summaries, comparisons, audit, a.data_manifest, datasets)
    # Publish completion only after all tables and the report have been written.
    dump(destination / 'audit.json', audit)
    print(json.dumps({k: audit[k] for k in ['all_complete', 'target_complete', 'safety_complete', 'data_sizes']}, ensure_ascii=False))
    if not audit['all_complete'] and not a.allow_partial:
        raise SystemExit('Incomplete or invalid experiment; all planned rows retained, no complete claim')


if __name__ == '__main__':
    main()
