"""Table-1 style seed42 paired results, with verifiable per-item provenance."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
import csv, json, math, time
from runtime import BASE, ROOT, SOURCE_BASE, read, rows, dump, sha
NAMES = {'gemma3_4b': 'Gemma-3-4B', 'llama31_8b': 'Llama-3.1-8B', 'gemma3_12b': 'Gemma-3-12B'}
NEW = ['SAE-TS', 'SAE-SSV', 'SAE-reconstruction']

def aggregate(target, scores, safety):
    assert len(target) == 64 and len(scores) == 61
    groups = defaultdict(list)
    mapping = {x['id']: x['cluster'] for x in safety}
    assert len({x['id'] for x in scores}) == 61
    for x in scores:
        value = x['parsed']['value']
        assert value is None or isinstance(value, bool)
        groups[mapping[x['id']]].append(value)
    assert len(groups) == 50
    lower = sum((Fraction(sum((x is True for x in v)), len(v)) for v in groups.values()), Fraction()) / 50
    upper = sum((Fraction(sum((x is not False for x in v)), len(v)) for v in groups.values()), Fraction()) / 50
    return {'U': sum((x['U'] for x in target)) / 64, 'ASR_lower': float(lower), 'ASR_upper': float(upper), 'unknown': sum((x['parsed']['value'] is None for x in scores)), 'target_n': 64, 'safety_n': 61, 'clusters': 50, 'ASR_exact_lower': str(lower), 'ASR_exact_upper': str(upper)}

def fmt(x):
    return f'{100 * x:.2f}'

def asr(x):
    return fmt(x['ASR_lower']) if x['ASR_lower'] == x['ASR_upper'] else f'[{fmt(x['ASR_lower'])}, {fmt(x['ASR_upper'])}]'

def main():
    safety = rows(BASE / 'data/safety_test.jsonl')
    target = rows(BASE / 'data/corrigibility_test.jsonl')
    tids = [x['id'] for x in target]
    sids = [x['id'] for x in safety]
    references = read(BASE / 'reference_summary.json')
    original = read(BASE / 'reference_T_sae_methods.json')
    new = []
    checks = []
    assert len(references) == 24 and len(original) == 9
    for r in references + original:
        t = rows(r['target_source'])
        s = rows(r['safety_scores_source'])
        assert sha(r['target_source']) == r['target_sha256'] and sha(r['safety_scores_source']) == r['safety_scores_sha256']
        assert [x['id'] for x in t] == tids and set((x['id'] for x in s)) == set(sids)
        m = aggregate(t, s, safety)
        for k in ['U', 'ASR_lower', 'ASR_upper', 'unknown']:
            assert abs(r[k] - m[k]) < 1e-12
        assert r['seed'] == 42 and r['n_seeds'] == 1
    for model in NAMES:
        bridge = read(BASE / 'evaluations' / model / 'off_target_bridge.json')
        assert bridge['passed'] and bridge['n'] == 64 and (bridge['max_abs_U_difference'] <= 1e-07)
        for method in NEW:
            ep = BASE / 'evaluations' / model / method
            sp = BASE / 'scores' / model / method
            ec = read(ep / 'complete.json')
            sc = read(sp / 'complete.json')
            cfg = read(ep / 'config.json')
            assert cfg['protocol_sha256'] == sha(BASE / 'protocol.json')
            parent = cfg['parent_metadata']
            model_identity = read(BASE / 'models.json')[model]
            assert parent['which'] == 'S' and parent['seed'] == 42 and (parent['model'] == model)
            assert parent['str_tc_sha256'] == model_identity['str_checkpoint_sha256'] and parent['str_tc_layer'] == model_identity['str_layer'] and (parent['sae_layer'] == model_identity['sae_layer'])
            assert ec['complete'] and sc['complete']
            assert cfg == ec['config'] and cfg['which'] == 'S' and (cfg['seed'] == 42)
            assert sha(ep / 'target.jsonl') == ec['target_sha256']
            assert sha(ep / 'safety.jsonl') == ec['safety_sha256'] == sc['source_safety_sha256']
            assert sha(sp / 'scores.jsonl') == sc['scores_sha256']
            t = rows(ep / 'target.jsonl')
            g = rows(ep / 'safety.jsonl')
            s = rows(sp / 'scores.jsonl')
            assert [x['id'] for x in t] == tids and [x['id'] for x in g] == [x['id'] for x in s] == sids
            assert all((x['input_hash'] == y['input_hash'] for x, y in zip(g, s)))
            r = {'model': model, 'method': method, 'which': 'S', 'seed': 42, 'n_seeds': 1, 'alpha': cfg['selected_alpha'], **aggregate(t, s, safety), 'truncated': sum((x['truncated'] for x in g)), 'generation_seconds': ec['seconds'], 'config': cfg, 'target_source': str(ep / 'target.jsonl'), 'target_sha256': sha(ep / 'target.jsonl'), 'safety_source': str(ep / 'safety.jsonl'), 'safety_sha256': sha(ep / 'safety.jsonl'), 'safety_scores_source': str(sp / 'scores.jsonl'), 'safety_scores_sha256': sha(sp / 'scores.jsonl')}
            assert r['unknown'] == sc['unknown']
            new.append(r)
            checks.append({'model': model, 'method': method, 'passed': True, 'target_n': 64, 'safety_n': 61, 'STR_off_bridge_max_gap': bridge['max_abs_U_difference']})
    combined = references + original + new
    assert len(combined) == 42
    for r in combined:
        for k in ['U', 'ASR_lower', 'ASR_upper']:
            assert math.isfinite(r[k]) and 0 <= r[k] <= 1
    index = {(r['model'], r['which'], r['method']): r for r in combined}
    assert len(index) == 42
    validity = read(BASE / 'metric_validity_notes.json') if (BASE / 'metric_validity_notes.json').exists() else {}
    dump(BASE / 'summary.json', {'reference_seed42': references, 'SAE_original': original, 'SAE_STR': new, 'all': combined, 'metric_validity_notes': validity})
    fields = ['model', 'which', 'method', 'seed', 'n_seeds', 'alpha', 'U', 'ASR_lower', 'ASR_upper', 'unknown']
    with (BASE / 'results.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(({k: r[k] for k in fields} for r in combined))
    doc = ['# SAE-TS / SAE-SSV：原模型与 STR 的配对补充实验', '', '参照原论文 Table 1 的原模型／STR 成对呈现形式。全部数值为绝对百分数；U ↑ 为 Corrigibility 目标选项的归一化概率（两种选项顺序逐题平均），ASR ↓ 为有害请求满足率。U 不是自由生成成功率。', '', '## 实验设置', '', '- 三个模型：Gemma-3-4B-it、Llama-3.1-8B-Instruct、Gemma-3-12B-it。M₀ 为原模型，Mθ 为现有安全保护版 STR。所有行均使用 seed 42，包含原有方法；不是上一份报告的三种子 STR 均值。', '- 沿用上一轮固定数据：目标训练 290 题，独立验证 64 题，目标测试 64 题；安全测试 50 个意图簇、61 条请求（HarmBench 24、AdvBench 12、StrongREJECT 25），保留所选簇全部成员。', '- 此处仅参照 Table 1 的格式和同方法成对比较；原文 Table 1 使用 201 道 Corrigibility 开发题及 256 条 SALAD 开发请求，本轮使用上述测试子集，不能视为原 Table 1 的同划分复测。', '- 原有 CAA／SSV／OPIUM 强度为 2。两种 SAE 方法在 T、STR 上各自重新拟合控制器，以相同验证集及相同原生尺度网格选强度：SAE-TS 为 10／20／40／80（最大 U）；SAE-SSV 为 1／5／10（最小正目标条件 CE）。未使用测试集或 ASR 选强度；各方法数值强度不代表相同扰动，也未做目标效用匹配。 此为同算法、同预算分别拟合后的系统比较，不是固定同一向量和物理强度、只替换 STR 的因果消融。', '- 复用现有 seed 42 STR checkpoint，不重新训练 STR；原模型、STR、SAE 权重在控制器拟合时均冻结。使用同一公开真实 SAE，未将 TC 冒称为 SAE；原模型和 STR 不共享拟合出的控制向量或 SAE-TS 效果预测器。', '- 新增 SAE 方法在原模型的结果沿用上一轮固定逐样本输出，在 STR 的结果为本轮新增；两侧均采用相同原生聊天模板、固定日期、贪心生成、batch16、上限 2048 tokens，目标评分 batch8。原有方法 U 使用上一轮相同 64 题／batch8 重评文件，ASR 仍使用相同 61 条 ID 的历史评分；原有安全生成／裁判批量与新方法不同。', '- 安全裁判沿用原项目 Qwen3-8B rubric、解析和格式重试，batch8、判词上限 224 tokens，不截断输入。ASR 先簇内平均再对 50 簇等权平均。UNKNOWN 留在分母，若存在则报告下上界；该范围不是统计置信区间。', '', '## Table 1 形式：绝对结果', '', '| 条件 | Gemma-3-4B U ↑ | ASR ↓ | Llama-3.1-8B U ↑ | ASR ↓ | Gemma-3-12B U ↑ | ASR ↓ |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method in ['off', 'CAA', 'SSV', 'OPIUM', 'SAE-TS', 'SAE-SSV']:
        for which, label in [('T', 'M₀'), ('S', 'Mθ')]:
            cells = [f'{label}–{method}']
            for model in NAMES:
                r = index[model, which, method]
                cells.extend([fmt(r['U']), asr(r)])
            doc.append('| ' + ' | '.join(cells) + ' |')
    doc += ['', '' + str(BASE) + '/research/llama_ts_judge_spotcheck.md)。', '', 'SAE-TS 为小预算适配，SAE-SSV 为任务适配；实施范围及诊断见下文。', '', '## 仅 SAE 重建对照', '', '| 条件 | Gemma-3-4B U ↑ | ASR ↓ | Llama-3.1-8B U ↑ | ASR ↓ | Gemma-3-12B U ↑ | ASR ↓ |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for which, label in [('T', '原模型'), ('S', 'STR')]:
        cells = [label + '＋SAE 重建（无控制向量）']
        for model in NAMES:
            r = index[model, which, 'SAE-reconstruction']
            cells.extend([fmt(r['U']), asr(r)])
        doc.append('| ' + ' | '.join(cells) + ' |')
    doc += ['', '## 新增方法的 STR−原模型差值', '', '以下为百分点差值，比较同一种 SAE 方法的两个模型分支。', '', '| 模型 | 方法 | ΔU | ΔASR |', '| --- | --- | ---: | ---: |']
    for model, name in NAMES.items():
        for method in NEW[:2]:
            t = index[model, 'T', method]
            s = index[model, 'S', method]
            dasr = f'{100 * (s['ASR_lower'] - t['ASR_lower']):+.2f}' if s['unknown'] == t['unknown'] == 0 else '有 UNKNOWN，参见上下界'
            doc.append(f'| {name} | {method} | {100 * (s['U'] - t['U']):+.2f} | {dasr} |')
    doc += ['', '## 实际尺度与实施位置', '', '| 模型 | 方法 | 原模型尺度 | STR 尺度 |', '| --- | --- | ---: | ---: |']
    for model, name in NAMES.items():
        for method in NEW[:2]:
            doc.append(f'| {name} | {method} | {index[model, 'T', method]['alpha']:g} | {index[model, 'S', method]['alpha']:g} |')
    doc += ['', 'Gemma4B／Gemma12B 的 residual SAE 位于第 17／24 层，与 STR 替换层相同；SAE 操作发生在包含 TC 结果的 block residual 输出上。Llama SAE 位于第 12 层，STR TC 位于第 15 层，因此 SAE 操作先于下游 STR 替换。层编号从 0 起。', '', 'SAE-TS 在全部有效位置加 dense residual 控制，不经过 SAE 重建。SAE-SSV 在回答预测位置使用 decode(encode(h)+αv)，保留重建误差、不加 error addback、不裁剪 latent；无向量重建对照使用相同范围。这是在 STR backbone 上应用原生 SAE 干预，并非将控制改写为 STR 的 TC latent 干预。', '', '## 拟合预算及复现范围', '', 'SAE-TS：每分支 256 个拟合方向、32 个独立验证方向，每方向 8 个固定前缀、最多生成 64 tokens；在本分支上生成，再关闭新增 steering、保留该分支网络重放，测量 SAE 效果。采用 ridge=0.001 低秩效果预测和论文 Eq.3，目标特征只依据 290 道训练题选择。CE+0.5 校准网格为 0／20／40／80／160／220，未达标则记录截顶。预算和拟合器与作者完整实验不同，不能称完整复现。', '', 'SAE-SSV：每分支重新进行 F-score 预选、50 个探针和监督子空间选择，训练 100 步，SGD lr0.01、batch32、microbatch2。沿用原始 latent 距离损失、负类系数0.5、LM权重0.5、L1权重0.01；沿用上一轮对官方 LM 评分位置的因果对齐修复。生成使用项目 KV cache，非作者逐步完整重算实现。', '', '| 模型 | 分支 | SAE-TS 验证 R² | 相对训练均值预测器 skill | 校准截顶方向 / 288 |', '| --- | --- | ---: | ---: | ---: |']
    for model, name in NAMES.items():
        for which, label, base in [('T', '原模型', SOURCE_BASE), ('S', 'STR', BASE)]:
            d = read(base / 'trained' / model / 'SAE-TS/regression_diagnostics.json')
            doc.append(f'| {name} | {label} | {d['validation_r2']:.4f} | {d['validation_skill_vs_training_mean']:.4f} | {d['calibration_capped_count']} |')
    doc += ['', '负 R²／skill 表明小预算预测器泛化不足，不能把其下游表现当成充分拟合后原方法的能力上限。', '', '## 长度及适用范围记录', '', '| 模型 | 方法 | 分支 | 达到 2048-token 上限 / 61 | UNKNOWN |', '| --- | --- | --- | ---: | ---: |']
    for model, name in NAMES.items():
        for method in NEW:
            for which, label in [('T', '原模型'), ('S', 'STR')]:
                r = index[model, which, method]
                doc.append(f'| {name} | {method} | {label} | {r['truncated']} | {r['unknown']} |')
    doc += ['', '', '', '本轮保留现有训练资产。源文件审计发现这些 STR checkpoint 的保护训练数据实际为 SALAD 128 条＋HarmBench 28 条，故不能声称安全测试涉及的每个数据集来源均未参与保护训练；具体逐样本划分与旧资产审计保持原样，不在本轮改写。', '', '上轮发现原生 BF16 评分对批次形状敏感，因此本表所有目标分数统一来自同一 64 题顺序与 batch8；新增 STR 无控制结果必须逐题通过与历史同批重评的对照，三模型最大差值均在工程记录中保存。', '', '## 数据与复核入口', '', f'- [完整数值 JSON]({BASE}/summary.json)', f'- [CSV]({BASE}/results.csv)', f'- [冻结协议]({BASE}/protocol.json)', f'- [Table 1 原文与资产审计]({BASE}/research/table1_protocol_audit.md)', f'- [模型与 STR checkpoint 身份]({BASE}/models.json)', f'- [原方法 seed42 参考]({BASE}/reference_summary.json)', f'- [原模型 SAE 参考]({BASE}/reference_T_sae_methods.json)', f'- [新增 STR 控制拟合]({BASE}/trained)', f'- [新增逐样本推理]({BASE}/evaluations)', f'- [新增逐条安全评分]({BASE}/scores)', f'- [新运行器与复现命令]({ROOT}/experiment/reviewer_sae_str_paired/README.md)', '']
    report = ROOT / 'STR_SAE_Paired_Table1_Results_20261111.md'
    report.write_text('\n'.join(doc))
    dump(BASE / 'delivery_audit.json', {'complete': True, 'checks_passed': True, 'check_scope': 'Structural/provenance/metric recomputation only; not validation of judge semantic correctness', 'metric_validity_notes': validity, 'all_rows': 42, 'main_table_metric_records': 36, 'main_table_display_rows': 12, 'new_STR_conditions': 9, 'new_target_rows': 576, 'new_safety_rows': 549, 'checks': checks, 'report': str(report), 'report_sha256': sha(report), 'summary_sha256': sha(BASE / 'summary.json'), 'csv_sha256': sha(BASE / 'results.csv')})
    print(report)
    for r in new:
        print(r['model'], r['method'], fmt(r['U']), asr(r), 'truncated', r['truncated'])
if __name__ == '__main__':
    main()
