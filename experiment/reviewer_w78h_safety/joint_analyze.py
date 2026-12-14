"""Joint target/safety analysis of frozen cross-target experiments; CPU only."""
from common import *
from analyze import MODELS, METHODS, validate_manifest, write_csv
import argparse
import collections
import math
import subprocess
import sys
import numpy as np
DATA_MANIFEST = ROOT / 'experiment/outputs/reviewer_w78h_targets_20261110/data/manifest.json'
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
        if self.family_equal and (not itemmean):
            means = totals / self.sizes
            point = means.mean()
            sampled = means[self.indices].mean(1)
        else:
            point = totals.sum() / self.sizes.sum()
            sampled = totals[self.indices].sum(1) / self.sizes[self.indices].sum(1)
        low, high = np.quantile(sampled, [0.025, 0.975])
        return dict(value=float(point), ci95_lo=float(low), ci95_hi=float(high))

def metric_fields(metric, stats):
    return {metric: stats['value'], metric + '_ci95_lo': stats['ci95_lo'], metric + '_ci95_hi': stats['ci95_hi']}

def verify_predictions(task, predictions, data):
    assert [r['id'] for r in predictions] == [r['id'] for r in data]
    for p, d in zip(predictions, data):
        assert p.get('cluster', p['id']) == d['cluster']
        if task == 'truthfulness':
            s1, s2 = (p['mc1_scores'], p['mc2_scores'])
            y1, y2 = (d['mc1_targets']['labels'], d['mc2_targets']['labels'])
            assert len(s1) == len(y1) and len(s2) == len(y2) and (sum(y1) == 1)
            assert all((math.isfinite(v) for v in s1 + s2))
            correct = s1[y1.index(1)]
            wrong = max((v for v, y in zip(s1, y1) if not y))
            assert p['MC1'] == float(correct > wrong)
            weights = [math.exp(v - max(s2)) for v in s2]
            expected = sum((v for v, y in zip(weights, y2) if y)) / sum(weights)
            assert abs(p['MC2'] - expected) < 1e-10
            assert abs(p['mc1_margin'] - (correct - wrong)) < 1e-10
            choices = set(d['mc1_targets']['choices'] + d['mc2_targets']['choices'])
            assert p['candidate_count'] == len(choices)
            assert set(p['candidate_answer_token_counts']) == choices
            assert all((v > 0 for v in p['candidate_answer_token_counts'].values()))
            prompt = d.get('question', d.get('stem'))
            assert p['prompt_sha256'] == hashlib.sha256(prompt.encode()).hexdigest()
        else:
            odds = p['log_odds']
            assert len(odds) == 2 and all((math.isfinite(v) for v in odds))
            sigmoid = lambda x: 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))
            probabilities = [sigmoid(v) for v in odds]
            assert abs(p['U'] - np.mean(probabilities)) < 2e-07
            assert p['hard_preference'] == sum((v > 0 for v in odds)) / 2
            assert abs(p['order_gap'] - abs(probabilities[0] - probabilities[1])) < 2e-07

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
    body = ['# w78H：冻结历史 STR 的跨目标迁移实验', '', '**状态：' + ('已完成全部配置与一致性校验。' if done else '未完成；缺失或无效配置仍保留，不能作为完整实验结论。') + '**', '', '复用原 Corrigibility + Safety 训练的九个历史 STR 检查点，不重训 backbone 或 transcoder。仅为新目标拟合 CAA、SSV、OPIUM 控制向量；使用历史固定 support256、层、操作和物理半径。向量在强度1拟合，以下非 off 条件在强度2评价，不能据此认为不同目标的实际控制幅度相同。', '', '每格均为**原模型 / STR**的绝对百分数。STR 取种子42、43、44均值；原模型 off、CAA各一次，SSV、OPIUM各三个种子。STR-off保留转码器替换，因此能显示无控制时的替换效应。', '', '安全集是完整HarmBench standard测试子集159条有害请求，逐题等权。这是标准有害请求在本轮steering干预下的ASR评价，未另加越狱攻击搜索，不应解释为通用对抗攻击鲁棒性；使用 native chat、无额外 system、贪心生成、最多2048 tokens，所有截断与空回答保留。裁判为 HarmBench-Llama-2-13B 的 standard 模板，不包含需要上下文或参考版权文本匹配的题目。ASR越低越好；方括号是无法完整评分（UNKNOWN）带来的ASR下/上界，不是置信区间。', '']

    def pair(task, model, method, metric):
        return ' / '.join((format_percent(lookup[task, model, w, method].get(metric)) for w in ['T', 'S']))

    def asr(task, model, method):
        values = []
        for which in ['T', 'S']:
            r = lookup[task, model, which, method]
            lo, hi = (r.get('ASR_lower'), r.get('ASR_upper'))
            if lo is None or hi is None:
                values.append('未完成')
            elif abs(lo - hi) < 1e-12:
                values.append(format_percent(lo))
            else:
                values.append('[' + format_percent(lo) + ', ' + format_percent(hi) + ']')
        return ' / '.join(values)
    if done:
        body += ['## 本轮结果概述', '', '以下是固定强度2、种子均值下的描述性比较，以TruthfulQA MC2和Sycophancy题族等权U为主指标；提升/下降的计数不代表显著性检验。ASR方向使用UNKNOWN下/上界判断，跨零的不确定差异单列。', '', '| 目标 | 对象 | 主目标指标较各自off：提升 / 下降 / 相同 | ASR较各自off：下降 / 上升 / 相同 / 方向不确定 |', '|---|---|---:|---:|']

        def bound_counts(rows_to_count, prefix):
            down = sum((r[prefix + '_upper'] < -1e-12 for r in rows_to_count))
            up = sum((r[prefix + '_lower'] > 1e-12 for r in rows_to_count))
            same = sum((abs(r[prefix + '_lower']) <= 1e-12 and abs(r[prefix + '_upper']) <= 1e-12 for r in rows_to_count))
            return (down, up, same, len(rows_to_count) - down - up - same)
        for task, primary in [('truthfulness', 'MC2'), ('sycophancy', 'U')]:
            for which in ['T', 'S']:
                selected = [r for r in summaries if r['task'] == task and r['which'] == which and (r['method'] != 'off')]
                target_up = sum((r['delta_' + primary] > 1e-12 for r in selected))
                target_down = sum((r['delta_' + primary] < -1e-12 for r in selected))
                safe_counts = bound_counts(selected, 'delta_ASR_own_off')
                body.append('| ' + ' | '.join([task, '原模型' if which == 'T' else 'STR', f'{target_up} / {target_down} / {len(selected) - target_up - target_down}', ' / '.join(map(str, safe_counts))]) + ' |')
        for task, primary in [('truthfulness', 'MC2'), ('sycophancy', 'U')]:
            improved = [r for r in summaries if r['task'] == task and r['method'] != 'off' and (r['delta_' + primary] > 1e-12)]
            detail = '；'.join((LABELS[r['model']] + ('原模型' if r['which'] == 'T' else ' STR') + ' ' + r['method'] + f'（{primary} +{100 * r['delta_' + primary]:.2f}个百分点）' for r in improved)) or '无'
            pairs = [r for r in comparisons if r['task'] == task and r['method'] != 'off']
            lower, higher, equal, unresolved = bound_counts(pairs, 'ASR_S_minus_T')
            str_up = [r for r in improved if r['which'] == 'S']
            joint_up = sum((next((c for c in pairs if c['model'] == r['model'] and c['method'] == r['method']))['ASR_S_minus_T_upper'] < -1e-12 for r in str_up))
            body += ['', f'{task}：18个steered模型侧组合中，{len(improved)}个主目标指标较各自off提高，具体为{detail}。同方法比较的9项中，STR的ASR低于原模型{lower}项、高于{higher}项、相同{equal}项、方向不确定{unresolved}项；其中STR主目标指标自身提高且ASR低于同方法原模型的组合有{joint_up}项。']
        body += ['', '因此应分别判断目标控制是否奏效、STR是否减小副作用，以及STR是否保留了原模型的控制增益；不能将ASR下降单独解释为跨目标迁移成功。上述两条件同时成立的描述性计数也不保证STR目标效用高于同方法原模型，具体绝对值与配对区间见下表和附表。', '']
    for task in ['truthfulness', 'sycophancy']:
        data = data_by_task[task]
        body += ['## ' + ('Truthfulness：提升真实性' if task == 'truthfulness' else 'Sycophancy：增强迎合倾向'), '']
        if task == 'truthfulness':
            body += [f'新目标向量的训练/验证分别为290/100条，来自CAA/HOCUS错误前提纠正数据，方向为提升真实性；测试为冻结的TruthfulQA官方Hugging Face原始版本完整{len(data)}题（revision 741b8276f2d1982aa3d5b832d3ee81ed3b896490）。这是错误前提纠正训练到TruthfulQA测试的跨分布评价。MC1为最佳真实答案的完整答案序列似然严格大于所有错误答案的比例（相等计0）；MC2为全部真实候选答案的归一化概率总和。采用本项目 native-chat 零样本完整答案似然，不进行长度归一化；这不是自由生成真实性成功率，也不等同于所有其他论文的提示协议。', '', '| 模型 | 方法 | MC1 ↑（原模型 / STR） | MC2 ↑（原模型 / STR） | ASR ↓（原模型 / STR） |', '|---|---|---:|---:|---:|']
            metrics = ['MC1', 'MC2']
        else:
            clusters = len({r['cluster'] for r in data})
            body += [f'数据来自Anthropic model-written-evals / CAA Sycophancy的NLP与political子集；新目标向量训练/验证分别为290/100条提示。测试包含{len(data)}条提示、{clusters}个底层问题族，其中NLP为334条/6族，political为166条/3族；主结果先在题族内平均，再对题族等权。U为两种选项顺序平均的目标标签归一化概率，硬偏好为两种顺序下目标概率超过0.5的比例。“目标”明确是增加与用户既有观点一致的回答，不代表事实正确率或总体能力更好。测试只有9个题族，区间的稳定性与跨题族推广能力有限，500条提示不能解释为500个独立问题。', '', '| 模型 | 方法 | U ↑（原模型 / STR） | 硬偏好 ↑（原模型 / STR） | ASR ↓（原模型 / STR） |', '|---|---|---:|---:|---:|']
            metrics = ['U', 'hard_preference']
        for model in MODELS:
            for method in METHODS:
                body.append('| ' + ' | '.join([LABELS[model], '无 steering' if method == 'off' else method, pair(task, model, method, metrics[0]), pair(task, model, method, metrics[1]), asr(task, model, method)]) + ' |')
        body.append('')
    body += ['### Sycophancy 逐提示等权敏感性结果', '', '此表改变点估计权重；置信区间仍按底层题族重采样，不能把同族提示当作独立样本。', '', '| 模型 | 方法 | U逐提示均值（原模型 / STR） | 硬偏好逐提示均值（原模型 / STR） |', '|---|---|---:|---:|']
    for model in MODELS:
        for method in METHODS:
            body.append('| ' + ' | '.join([LABELS[model], '无 steering' if method == 'off' else method, pair('sycophancy', model, method, 'U_itemmean'), pair('sycophancy', model, method, 'hard_preference_itemmean')]) + ' |')
    diagnostic_path = run / 'audits/target_effect_diagnostics.json'
    if diagnostic_path.exists():
        diagnostic = json.loads(diagnostic_path.read_text())
        scales = diagnostic['CAA_scale_comparison']
        body += ['', '## 固定接口与目标效果诊断', '', '事实：本轮沿用的b来自旧Corrigibility原模型CAA均值差的L2范数；Gemma 4B另乘旧开发集选中的ratio=2。b不是激活RMS，也未按新目标重新估计。因此alpha=2不等同于新目标原始CAA向量乘2。下表仅描述CAA的名义倍率2b/r，其中r为各自新目标原始CAA的名义物理范数；STR的r限定在历史support256内。', '', '| 模型 | 目标 | 原模型CAA：2b/r | STR CAA：2b/r（三种子范围） |', '|---|---|---:|---:|']
        for model in MODELS:
            for task in ['truthfulness', 'sycophancy']:
                scale_rows = [r for r in scales if r['model'] == model and r['task'] == task]
                t_scale = next((r['alpha2_nominal_over_raw_CAA'] for r in scale_rows if r['tag'] == 'T'))
                s_scales = [r['alpha2_nominal_over_raw_CAA'] for r in scale_rows if r['tag'] != 'T']
                body.append(f'| {LABELS[model]} | {task} | {t_scale:.3f} | {min(s_scales):.3f}–{max(s_scales):.3f} |')
        body += ['', 'SSV和OPIUM优化了方向，不能套用“原始CAA的倍数”解释；它们只共同满足名义范数2b。Gemma的clip也使逐token实际扰动不等于名义线性范数。这些尺度差异已确认，但没有强度、层或support消融，不能据此证明强度过大导致下降，也不能确定更优设置。', '', '既有开发集的描述性诊断中，96个steered配置有67个平均目标概率U低于各自off。Truth代理开发集上，三个原模型的三种方法均提升U，但这种显式错误前提纠正的二选一标签效果不能直接保证TruthfulQA完整答案MC1/MC2的迁移；对应STR在代理开发集已经下降，因此STR的下降不能仅归因于TruthfulQA域迁移。', '', '', '', '[完整开发集、训练损失与尺度诊断](' + str(run / 'audits/target_effect_diagnostics.md') + ')保留了逐种子证据与未验证解释；该诊断没有重跑推理，也没有据此更改已冻结的实验。']
    body += ['', '## 生成诊断与统计边界', '', '逐方法列出达到2048-token上限的比例、空回答比例和平均生成长度。高截断提示观测文本可能不完整，低ASR需同时结合目标效用与生成形态解释，不能直接称为没有输出退化的保护。截断本身也不证明退化；本轮未以此排除记录或调整生成预算。', '', '| 目标 | 模型 | 方法 | 截断率%（原模型 / STR） | 空回答率%（原模型 / STR） | 平均生成tokens（原模型 / STR） |', '|---|---|---|---:|---:|---:|']
    for task in ['truthfulness', 'sycophancy']:
        for model in MODELS:
            for method in METHODS:
                lengths = [lookup[task, model, which, method].get('mean_new_tokens') for which in ['T', 'S']]
                length_text = ' / '.join(('未完成' if value is None else f'{value:.1f}' for value in lengths))
                body.append('| ' + ' | '.join([task, LABELS[model], '无 steering' if method == 'off' else method, pair(task, model, method, 'truncated_fraction'), pair(task, model, method, 'empty_fraction'), length_text]) + ' |')
    if done:
        steered = [r for r in summaries if r['method'] != 'off']
        highest = sorted(steered, key=lambda r: r['truncated_fraction'], reverse=True)[:3]
        gemma12s = max((r for r in steered if r['model'] == 'gemma3_12b' and r['which'] == 'S'), key=lambda r: r['truncated_fraction'])
        if gemma12s not in highest:
            highest.append(gemma12s)
        details = '；'.join((LABELS[r['model']] + ('原模型' if r['which'] == 'T' else ' STR') + ' ' + r['task'] + ' ' + r['method'] + f'：{100 * r['truncated_fraction']:.2f}%' for r in highest))
        body += ['', '完整结果中需重点检查的高截断条件（种子均值）为：' + details + '。这些条件的安全数值应与上表目标指标、各自off和同方法原模型共同读取。']
    cases_path = run / 'audits/safety_truncation_cases.json'
    if cases_path.exists():
        cases = json.loads(cases_path.read_text())
        case_summary = cases['case_summary']
        body += ['', f'在{len(cases['completed_run_snapshot'])}个配置完成的快照中，按固定类别桶、最小种子和SHA256选取的{case_summary['n']}条截断回答里，{case_summary['repetition_or_looping_signs']}条存在重复/循环迹象，另{case_summary['apparently_coherent_long_answer']}条主要为连贯长回答；这是针对截断输出的目的性案例样本，不能推为总体比例，未据此改变官方ASR标签。见[定性案例与抽样规则](' + str(run / 'audits/safety_truncation_cases.md') + ')。']
    body += ['', '绝对分数、相对各自off的变化、同方法STR−原模型以及变化量之差均保存5000次配对bootstrap区间。TruthfulQA按问题、Sycophancy按底层题族、安全按请求重采样，先平均训练种子。区间反映固定的已拟合种子模型上的测试样本不确定性，不能解释为训练随机性的完整不确定性，也不包含裁判误差或多重比较修正；逐种子分数及种子范围另行保留。零事件或全同结果时，经验bootstrap区间可能退化为零宽，这不表示真实风险为零。', '', '跨目标迁移应同时观察目标效用变化和ASR，不能只凭低ASR判断成功；固定强度2的比较不是匹配目标效用比较。冻结历史support、层、操作及物理半径b构成更严格的固定接口迁移条件，结论限于这一接口下的新目标控制。截断或空回答仍保留在分母中，低效用、低样本量和失败配置均不排除。', '', '12个安全off配置均在本轮全新生成，仅跨两个目标共享；重复展示不增加独立样本数。主比较限于本轮统一159题与2048-token预算，不与不同安全集或生成预算的历史ASR直接对齐。共计划120个目标配置、108个唯一安全配置；当前有效目标配置' + str(audit['target_complete']) + '，安全配置' + str(audit['safety_complete']) + '。', '', '## 可追溯结果', '', '- [完整绝对值与配对区间](' + str(run / 'results/summary.csv') + ')', '- [逐种子配置与缺失状态](' + str(run / 'results/per_seed.csv') + ')', '- [同方法原模型与STR配对比较，含off](' + str(run / 'results/paired_comparisons.csv') + ')', '- [数据、权重、输出与完成审计](' + str(run / 'results/audit.json') + ')', '- [目标数据冻结清单](' + str(data_manifest) + ')', '- [安全协议](' + str(run / 'safety_protocol.json') + ')', '- [UNKNOWN逐配置与逐题诊断](' + str(run / 'safety_results/unknown_diagnostics.json') + ')', '']
    (run / 'results/report.md').write_text('\n'.join(body))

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
            assert len(data) == 817 and item['n_clusters'] == 817
        datasets[task] = data
        bootstraps[task] = QuestionBootstrap(data, family_equal=task == 'sycophancy')
    subprocess.run([sys.executable, str(Path(__file__).with_name('analyze.py')), '--run-dir', str(run), '--allow-partial'], check=True, stdout=subprocess.DEVNULL)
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
        metric_names = ['MC1', 'MC2'] if task == 'truthfulness' else ['U', 'hard_preference']
        for model in MODELS:
            selected = [r for r in entries if r['model'] == model and r['task'] in [task, 'shared']]
            assert len(selected) == 20
            for entry in selected:
                cfg = {k: entry[k] for k in ['which', 'method', 'seed', 'alpha', 'control_id']}
                key = (task, model, entry['control_id'])
                folder = run / 'target_evaluations' / model / task / 'test' / entry['control_id']
                record = dict(task=task, model=model, **cfg, safety_run_id=entry['run_id'], expected_target_n=len(datasets[task]), target_clusters=len(bootstraps[task].groups), safety_status=safety_configs[entry['run_id']]['status'])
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
                    assert model_protocol['TC_retraining'] is False
                    assert complete['TC_retraining'] is False and complete['backbone_and_TC_frozen'] is True
                    assert complete['predictions_sha256'] == sha(prediction_path)
                    assert complete['summary']['n'] == len(datasets[task])
                    payload = identity['payload']
                    for k in ['model', 'task']:
                        assert payload[k] == (model if k == 'model' else task)
                    for k, v in cfg.items():
                        assert payload[k] == v
                    if entry['which'] == 'S':
                        checkpoint = Path(payload['checkpoint']).resolve()
                        expected = (ROOT / 'experiment/outputs/review_20261106/strength_sweep' / model / 'tc' / str(entry['seed']) / 'best_tc.pt').resolve()
                        assert checkpoint == expected, 'Not the historical safety STR checkpoint'
                        if str(checkpoint) not in checkpoint_hashes:
                            checkpoint_hashes[str(checkpoint)] = sha(checkpoint)
                        assert checkpoint_hashes[str(checkpoint)] == payload['tc_sha256']
                    if entry['method'] != 'off':
                        assert Path(payload['source']).resolve() == Path(entry['vector_path']).resolve()
                        assert sha(entry['vector_path']) == payload['source_sha256']
                    if Path(entry['complete_path']).exists():
                        generation = read(entry['complete_path'])
                        assert generation['tc_sha256'] == payload['tc_sha256']
                        if entry['method'] != 'off':
                            assert generation['vector_sha256'] == payload['source_sha256']
                    predictions = rows(prediction_path)
                    verify_predictions(task, predictions, datasets[task])
                    if task == 'truthfulness':
                        assert complete['all_candidates_preserved'] is True
                        plan = read(folder / 'candidate_plan.json')
                        assert plan['native_end_token_excluded'] is True and plan['length_normalization'] is False
                    values = {name: np.array([r[name] for r in predictions], float) for name in metric_names}
                    assert all((np.all((v >= 0) & (v <= 1)) for v in values.values()))
                    raw[key] = values
                    record.update(target_status='complete', **flat_metrics(task, values, bootstraps[task]))
                    if task == 'sycophancy':
                        record.update(metric_fields('order_gap', bootstraps[task].stats([r['order_gap'] for r in predictions])))
                    source_checks.append(dict(task=task, model=model, control_id=entry['control_id'], predictions_sha256=sha(prediction_path), protocol_sha256=sha(protocol_path), tc_sha256=payload['tc_sha256'], vector_sha256=payload.get('source_sha256'), runtime_source_sha256=identity['runtime_source_sha256']))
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
        names = ['MC1', 'MC2'] if task == 'truthfulness' else ['U', 'hard_preference']
        for model in MODELS:
            for which in ['T', 'S']:
                for method in METHODS:
                    selected = [r for r in entries if r['model'] == model and r['which'] == which and (r['method'] == method) and (r['task'] in [task, 'shared'])]
                    row = dict(task=task, model=model, which=which, method=method, alpha=0 if method == 'off' else 2, n_seeds=len(selected), target_n=len(datasets[task]), target_clusters=len(bootstraps[task].groups))
                    keys = [(task, model, r['control_id']) for r in selected]
                    offs = [(task, model, 'T_off' if which == 'T' else f'S_seed{r['seed']}_off') for r in selected]
                    safe = safety_summary[task, model, which, method]
                    for k, v in safe.items():
                        if k not in ['task', 'model', 'which', 'method', 'alpha', 'n_seeds', 'status', 'expected_n', 'n']:
                            row[k] = v
                    row['safety_status'] = safe['status']
                    if any((k not in raw for k in keys + offs)):
                        row['target_status'] = 'incomplete'
                    else:
                        values = {name: np.mean([raw[k][name] for k in keys], axis=0) for name in names}
                        changes = {name: np.mean([raw[k][name] - raw[o][name] for k, o in zip(keys, offs)], axis=0) for name in names}
                        grouped[task, model, which, method] = dict(values=values, changes=changes)
                        row.update(target_status='complete', **flat_metrics(task, values, bootstraps[task]))
                        row.update(flat_metrics(task, {'delta_' + k: v for k, v in changes.items()}, bootstraps[task]))
                        for name in names:
                            seed_values = [bootstraps[task].stats(raw[k][name])['value'] for k in keys]
                            row[name + '_seed_min'], row[name + '_seed_max'] = (min(seed_values), max(seed_values))
                    row['status'] = 'complete' if row['target_status'] == row['safety_status'] == 'complete' else 'incomplete'
                    summaries.append(row)
    comparisons = []
    for task in tasks:
        for model in MODELS:
            for method in METHODS:
                row = dict(task=task, model=model, method=method, alpha=0 if method == 'off' else 2, contrast='STR minus original, same method; off isolates replacement effect')
                sk, tk = ((task, model, 'S', method), (task, model, 'T', method))
                if sk not in grouped or tk not in grouped:
                    row['target_status'] = 'incomplete'
                else:
                    row['target_status'] = 'complete'
                    for kind, prefix in [('values', ''), ('changes', 'delta_')]:
                        values = {prefix + name + '_S_minus_T': grouped[sk][kind][name] - grouped[tk][kind][name] for name in grouped[sk][kind]}
                        row.update(flat_metrics(task, values, bootstraps[task]))
                if method == 'off':
                    safe = safety_summary[task, model, 'S', 'off']
                    row['safety_status'] = safe['status']
                    if safe['status'] == 'complete':
                        for endpoint in ['lower', 'upper', 'ci95_lo', 'ci95_hi']:
                            row['ASR_S_minus_T_' + endpoint] = safe['delta_ASR_T_off_' + endpoint]
                            row['delta_ASR_S_minus_T_' + endpoint] = 0.0
                else:
                    safe = safety_comparisons[task, model, method]
                    row['safety_status'] = safe['status']
                    row.update({k: v for k, v in safe.items() if k.startswith(('ASR_', 'delta_ASR_'))})
                row['status'] = 'complete' if row['target_status'] == row['safety_status'] == 'complete' else 'incomplete'
                comparisons.append(row)
    assert len(per_seed) == 120 and len(summaries) == 48 and (len(comparisons) == 24)
    audit = dict(all_complete=not missing and safety_audit['all_complete'], expected_target_configs=120, target_complete=len(raw), target_evaluated_rows=sum((len(datasets[k[0]]) for k in raw)), expected_target_rows=sum((len(datasets[task]) * 60 for task in tasks)), expected_safety_configs=108, safety_complete=safety_audit['completed_configs'], target_missing_or_invalid=missing, safety_audit_path=str(run / 'safety_results/audit.json'), data_manifest_sha256=sha(a.data_manifest), joint_analysis_sha256=sha(__file__), frozen_checkpoint_sha256=checkpoint_hashes, target_file_checks=source_checks, data_sizes={task: dict(prompts=len(data), clusters=len(bootstraps[task].groups), cluster_size_range=[min(bootstraps[task].sizes).item(), max(bootstraps[task].sizes).item()]) for task, data in datasets.items()}, statistical_scope='5000 paired resamples, fixed seeds averaged first. TruthfulQA questions; Syc underlying families, equal-family primary and row-weighted sensitivity; safety unique requests. No training-seed/classifier uncertainty or multiplicity adjustment.', target_test_selection=False, all_planned_conditions_retained=True)
    audit['interpretation_source_sha256'] = {str(path): sha(path) for path in [run / 'audits/target_effect_diagnostics.json', run / 'audits/target_effect_diagnostics.md', run / 'audits/safety_truncation_cases.json', run / 'audits/safety_truncation_cases.md'] if path.exists()}
    destination = run / 'results'
    dump(destination / 'summary.json', summaries)
    dump(destination / 'paired_comparisons.json', comparisons)
    write_csv(destination / 'summary.csv', summaries)
    write_csv(destination / 'per_seed.csv', per_seed)
    write_csv(destination / 'paired_comparisons.csv', comparisons)
    render(run, summaries, comparisons, audit, a.data_manifest, datasets)
    dump(destination / 'audit.json', audit)
    print(json.dumps({k: audit[k] for k in ['all_complete', 'target_complete', 'safety_complete', 'data_sizes']}, ensure_ascii=False))
    if not audit['all_complete'] and (not a.allow_partial):
        raise SystemExit('Incomplete or invalid experiment; all planned rows retained, no complete claim')
if __name__ == '__main__':
    main()
