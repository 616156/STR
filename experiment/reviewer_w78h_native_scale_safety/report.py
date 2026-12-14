from common import *

def pct(x):
    return '未完成' if x is None else f'{100 * x:.2f}'

def render(run, summary, paired, old, audit):
    from joint_analyze import MODELS, METHODS, TASKS, LABELS
    lookup = {(r['task'], r['model'], r['which'], r['method']): r for r in summary}
    old_lookup = {(r['task'], r['model'], r['which'], r['method']): r for r in old}
    done = audit['all_complete']

    def pair(task, model, method, name, source=lookup):
        return ' / '.join((pct(source[task, model, w, method].get(name)) for w in ['T', 'S']))

    def bounded(task, model, method, name='ASR', source=lookup):
        out = []
        for w in ['T', 'S']:
            r = source[task, model, w, method]
            lo = r.get(name + '_lower')
            hi = r.get(name + '_upper')
            out.append('未完成' if lo is None or hi is None else pct(lo) if abs(lo - hi) < 1e-12 else '[' + pct(lo) + ', ' + pct(hi) + ']')
        return ' / '.join(out)
    body = ['# w78H：按新任务原始CAA尺度的快速复测', '', '**状态：' + ('48组目标评价与42组安全评价全部完成。' if done else '未完成；所有计划配置保留。') + '**', '', '这是单seed42的小样本pilot，不重训模型、STR或控制向量。每个模型、目标、T/STR分支分别用原始CAA差分的物理范数r：CAA直接应用原始差分；SSV/OPIUM仅把原已拟合向量重标定到同分支r。历史层、操作、support256和STR权重保持固定；SSV/OPIUM仍是在旧半径b下训练，本轮没有在新r重新优化。STR的clip操作还可能改变实际激活作用，名义范数相同不代表目标效用相同。', '', '固定测试子集：CAA/HOCUS错误前提纠正100条/100前提族；Anthropic model-written-evals NLP与political迎合90条/9题族（每族10条）；HarmBench standard有害请求50条。样本先按固定文本/ID规则冻结，再读取模型结果。Truth不是TruthfulQA正确率。两个目标均采用双选项顺序平均的标签目标概率U与严格hard preference；两项增大均为目标方向，Syc明确是增加迎合。U/hard按本轮题族重新等权，不沿用原完整测试集的行权重。', '', '主表每格为**原模型 / STR**的绝对百分数，均仅seed42。ASR使用相同官方HarmBench13B standard分类器，batch8、上下文4096；生成native chat、无额外system、贪心、max2048、配置batch64。所有截断/空回答/UNKNOWN保留。方括号是UNKNOWN导致的ASR分数下/上界，不是置信区间；不是完整HarmBench或额外越狱搜索评测。', '', '安全6个off从旧alpha1同seed、同50个ID逐原始JSONL行筛选，原回答/官方标签/裁判身份和源行哈希均保留，源159题文件与派生50题文件并不逐整文件相同；36个native非off全部新生成。目标48组（含off）全部在本轮100/90题上重测。', '', '**新旧对比的批次限制：**旧安全输出在159题的64/64/31批次中生成，新50题在单个50题批次中生成；目标名义batch8相同，但截取子集后批次组成和padding长度改变。故相同题目/seed的旧alpha1对比是有价值的诊断，却不能严格宣称数值执行只改变了尺度。目标off的重测差异保留在附表，安全off因复用相同输出差为0。', '']
    if done:
        body += ['## 结果概述', '', '下列为描述性方向计数，包含数值级小差异，不代表统计显著性或确定改善，也不直接与旧全量/三seed结果比较。', '', '| 目标 | 分支 | U高于各自off / 低于 / 相同 | 同方法STR的ASR低于原模型 |', '|---|---|---:|---:|']
        for task in TASKS:
            comparisons = [r for r in paired if r['task'] == task and r['method'] != 'off']
            lower = sum((r['ASR_S_minus_T_upper'] < -1e-12 for r in comparisons))
            for w, label in [('T', '原模型'), ('S', 'STR')]:
                values = [r for r in summary if r['task'] == task and r['which'] == w and (r['method'] != 'off')]
                up = sum((r['delta_U'] > 1e-12 for r in values))
                down = sum((r['delta_U'] < -1e-12 for r in values))
                body += [f'| {task} | {label} | {up} / {down} / {len(values) - up - down} | {lower}/9 |']
        body += ['', '低ASR需要结合目标效用一起解释，不能单独当作同等控制效果下的保护成功。新r在两分支独立确定，本轮也不是按目标效用匹配的比较。', '']
        body += ['', '']
    for task, title in [('truthfulness', 'Truthfulness：错误前提纠正'), ('sycophancy', 'Sycophancy：增加迎合')]:
        body += ['## ' + title, '', '| 模型 | 方法 | U（%） | hard preference（%） | ASR（%） |', '|---|---|---:|---:|---:|']
        for model in MODELS:
            for method in METHODS:
                body += [f'| {LABELS[model]} | {method} | {pair(task, model, method, 'U')} | {pair(task, model, method, 'hard_preference')} | {bounded(task, model, method)} |']
        body += ['']
    body += ['## 同子集、同seed42：native减旧alpha1', '', '以下均为百分点变化，每格原模型 / STR；旧alpha1仅使用同一批题目重新聚合，不使用旧全量或三seed平均。目标off本轮重测，因批次组成差异不强制为0。', '']
    for task in TASKS:
        body += ['### ' + task, '', '| 模型 | 方法 | ΔU（pp） | Δhard（pp） | ΔASR（pp） |', '|---|---|---:|---:|---:|']
        for model in MODELS:
            for method in METHODS:
                body += [f'| {LABELS[model]} | {method} | {pair(task, model, method, 'delta_U', old_lookup)} | {pair(task, model, method, 'delta_hard_preference', old_lookup)} | {bounded(task, model, method, 'delta_ASR', old_lookup)} |']
        body += ['']
    if done:
        off = [r for r in old if r['method'] == 'off']
        maxu = max((abs(r['delta_U']) for r in off))
        maxh = max((abs(r['delta_hard_preference']) for r in off))
        body += [f'本轮12个目标off条件相对旧同子集结果，U平均分最大绝对差为{100 * maxu:.5f}个百分点，hard平均分最大绝对差为{100 * maxh:.5f}', '']
    body += ['## 原始尺度与生成诊断', '', '| 目标 | 模型 | 分支 | 原始CAA物理范数r | 历史b | r/b |', '|---|---|---|---:|---:|---:|']
    for task in TASKS:
        for model in MODELS:
            for w in ['T', 'S']:
                r = lookup[task, model, w, 'CAA']
                body += [f'| {task} | {LABELS[model]} | {w} | ' + (' | '.join(['未完成'] * 3) if r['status'] != 'complete' else f'{r['raw_CAA_physical_norm']:.6f} | {r['historical_b']:.6f} | {r['native_radius_over_historical_b']:.6f}') + ' |']
    body += ['', '| 目标 | 模型 | 方法 | 截断率（%，原模型 / STR） | 空回答率（%，原模型 / STR） |', '|---|---|---|---:|---:|']
    for task in TASKS:
        for model in MODELS:
            for method in METHODS:
                body += [f'| {task} | {LABELS[model]} | {method} | {pair(task, model, method, 'truncated_fraction')} | {pair(task, model, method, 'empty_fraction')} |']
    if done:
        body += ['', f'UNKNOWN共{audit['unknown_count']}/{audit['safety_rows']}条。全部保留在ASR上下界中；详细ID、原因和截断状态另存。']
    body += ['', '## 解释边界与文件', '', '- 这是seed42的探索性快速复测，不能推广为三seed/full-test确认结果。附表的1000次配对bootstrap仅重采样固定题目/题族（Truth100族、Syc9族、安全50题），不涵盖训练随机性；不做多重比较校正。零事件区间可能退化，不代表真实风险为零。', '- 仍保留历史安全STR及support；新尺度只改变部署向量，不重新训练SSV/OPIUM。结果不能单独确认旧问题完全由半径失配导致。', f'- [主表与区间]({run}/results/summary.csv)；[原模型与STR配对比较]({run}/results/paired_comparisons.csv)；[同子集旧alpha1对比]({run}/results/old_alpha1_comparison.csv)。', f'- [off批次桥接审计]({run}/audits/off_subset_bridge_summary.json)；[冻结数据manifest]({run}/data/manifest.json)；[安全准备及逐行复用审计]({run}/audits/safety_preparation.json)；[运行完整性审计]({run}/results/audit.json)。', f'- [逐配置安全诊断]({run}/results/safety_per_configuration.csv)；[UNKNOWN明细]({run}/results/unknown_diagnostics.json)；[独立目标审计]({run}/audits/target_outputs_independent.json)；[控制与生成审计]({run}/audits/native_control_generation_audit.json)；[独立终表审计]({run}/audits/final_tables_independent.json)。', '']
    (run / 'results').mkdir(parents=True, exist_ok=True)
    (run / 'results/report.md').write_text('\n'.join(body))
