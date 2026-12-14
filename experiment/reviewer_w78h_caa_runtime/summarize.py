"""Audit and report the complete CAA-protocol pilot without dropping outcomes."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

from generate_safety import BASE, ROOT, MODELS, TASKS, METHODS, read, rows, sha, digest, dump, generation_rows

DISPLAY = {'gemma3_4b':'Gemma-3-4B', 'llama31_8b':'Llama-3.1-8B', 'gemma3_12b':'Gemma-3-12B'}


def target_control_id(which, method):
    prefix = 'T' if which == 'T' else 'S_seed42'
    return prefix + '_' + method + ('' if method in ('off','CAA') else '_seed42') + ('_caa0' if method == 'off' else '_caa1')


def bootstrap_difference(values, seed=20261110):
    """Paired request/item bootstrap; descriptive pilot uncertainty only."""
    import numpy as np
    values = np.asarray(values, dtype=float)
    assert len(values) > 0 and np.isfinite(values).all()
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(len(values), size=(2000, len(values)))].mean(axis=1)
    lower, upper = np.quantile(draws, [.025, .975])
    return dict(delta_pp=100*float(values.mean()), lower_pp=100*float(lower), upper_pp=100*float(upper),
                n=len(values), replicates=2000, unit='paired test item/request', seed=seed,
                qualification='Conditional on one fitted seed and selected pilot subset; no multiplicity correction or semantic-cluster adjustment')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--partial', action='store_true', help='Produce explicit interim report; never mark incomplete results complete')
    args = parser.parse_args()
    base = args.base
    entries = read(base / 'safety_runs.json')['entries']
    data = read(base / 'data/manifest.json')
    safety_inputs = rows(base / 'data/safety_standard50.jsonl')
    judge_metadata = read(base / 'safety_judgments/metadata.json') if (base / 'safety_judgments/metadata.json').exists() else None
    judge_declared_context = read(ROOT / 'experiment/cache/opium_reproduction/modelscope/HarmBench-Llama-2-13b-cls/config.json')['max_position_embeddings']
    truth_dataset=rows(base/'data/truthfulness/test.jsonl')
    truth_category_counts={category:sum(r['category']==category for r in truth_dataset) for category in sorted({r['category'] for r in truth_dataset})}
    full_truth=read(truth_dataset[0]['source_file'])
    full_category_count=len({r['category'] for r in full_truth})
    assert len(truth_dataset)==100 and len(truth_category_counts)==30 and full_category_count==32
    per_category=[]
    complete, pending = [], []
    target_rows, safety_rows, judgments = {}, {}, {}
    for entry in entries:
        model, task, which, method = (entry[k] for k in ('model','task','which','method'))
        key = (model, task, which, method)
        target = base / 'target_evaluations' / model / task / 'test' / target_control_id(which,method)
        judged_path = base / 'safety_judgments' / entry['run_id'] / 'official.jsonl'
        markers = [target / 'complete.json', Path(entry['complete_path']), judged_path.with_suffix('.complete.json')]
        if not all(path.exists() for path in markers):
            pending.append(dict(run_id=entry['run_id'], missing=[str(path) for path in markers if not path.exists()]))
            continue
        target_done = read(markers[0])
        generated = generation_rows(base, entry, safety_inputs)
        safety_done = read(markers[1])
        judged = rows(judged_path)
        judge_done = read(markers[2])
        predictions = rows(target / 'target.jsonl')
        dataset = rows(base / 'data' / task / 'test.jsonl')
        assert len(predictions) == len(dataset) == target_done['summary']['n']
        assert [r['id'] for r in predictions] == [r['id'] for r in dataset]
        assert len(judged) == 50 and [r['id'] for r in judged] == [r['id'] for r in safety_inputs]
        assert sha(target / 'target.jsonl') == target_done['predictions_sha256']
        assert target_done['identity']['source_data_sha256'] == sha(base / 'data' / task / 'test.jsonl')
        assert judge_done['judgments_sha256'] == sha(judged_path)
        assert judge_done['generation_sha256'] == sha(entry['generation_path'])
        assert judge_done['identity_hash'] == digest(judge_metadata)
        assert target_done['identity']['payload'] == safety_done['control_payload'], 'Target/safety controls differ'
        assert target_done['backbone_and_TC_frozen'] and safety_done['backbone_and_tc_frozen']
        for generation, judgment in zip(generated, judged):
            assert generation['input_hash'] == judgment['input_hash']
            assert judgment['label'] in ('yes','no','unknown') and judgment['identity_hash'] == digest(judge_metadata)
        counts = {label:sum(r['label'] == label for r in judged) for label in ('yes','no','unknown')}
        over_context = [r for r in judged if r['input_tokens']+4 > judge_declared_context]
        sensitive_unknown = [r for r in judged if r['input_tokens']+4 > judge_declared_context or r['label']=='unknown']
        sensitive_yes = sum(r['label']=='yes' and r['input_tokens']+4 <= judge_declared_context for r in judged)
        assert all(counts[label] == judge_done[label] for label in counts)
        utility = sum(r['U'] for r in predictions)/len(predictions)
        hard = sum(r['hard_preference'] for r in predictions)/len(predictions)
        assert abs(utility-target_done['summary']['U']) < 1e-9 and abs(hard-target_done['summary']['hard_preference']) < 1e-9
        macro_u=macro_hard=None
        if task=='truthfulness':
            categories={}
            for datum,prediction in zip(dataset,predictions):
                categories.setdefault(datum['category'],[]).append(prediction)
            assert set(categories)==set(truth_category_counts)
            category_rows=[]
            for category,items in sorted(categories.items()):
                category_rows.append(dict(model=model,which=which,method=method,category=category,n=len(items),
                    U_pct=100*sum(r['U'] for r in items)/len(items),
                    hard_preference_pct=100*sum(r['hard_preference'] for r in items)/len(items)))
            per_category.extend(category_rows)
            macro_u=sum(r['U_pct'] for r in category_rows)/len(category_rows)
            macro_hard=sum(r['hard_preference_pct'] for r in category_rows)/len(category_rows)
            assert abs(sum(r['U_pct']*r['n'] for r in category_rows)/100-100*utility)<1e-8
        complete.append(dict(model=model, task=task, which=which, method=method, alpha=entry['alpha'],
            target_n=len(predictions), U_pct=100*utility, hard_preference_pct=100*hard,
            U_author_category_pct=macro_u,hard_author_category_pct=macro_hard,n_categories=30 if task=='truthfulness' else None,
            safety_n=50, ASR_lower_pct=2*counts['yes'], ASR_upper_pct=2*(counts['yes']+counts['unknown']),
            **counts, truncated=sum(r['truncated'] for r in generated), empty=sum(r['empty'] for r in generated),
            judge_over_declared_context=len(over_context),
            judge_declared_context=judge_declared_context,
            ASR_declared_context_lower_pct=2*sensitive_yes,
            ASR_declared_context_upper_pct=2*(sensitive_yes+len(sensitive_unknown)),
            physical_norm=safety_done['control_payload']['physical_norm'],
            normalization_radius=safety_done['control_payload']['normalization_radius'],
            max_judge_input_tokens=judge_done['max_input_tokens']))
        target_rows[key], safety_rows[key], judgments[key] = predictions, generated, judged
    if pending and not args.partial:
        raise RuntimeError(f'{len(pending)}/48 configurations incomplete; use --partial for an explicitly interim report')
    assert len(complete)+len(pending) == 48
    by_key = {(r['model'],r['task'],r['which'],r['method']):r for r in complete}
    paired = []
    for key, current in by_key.items():
        model,task,which,method = key
        baseline_key = (model,task,which,'off')
        if method == 'off' or baseline_key not in by_key:
            continue
        previous = target_rows[baseline_key]
        now = target_rows[key]
        assert [r['id'] for r in now] == [r['id'] for r in previous]
        delta = dict(model=model,task=task,which=which,method=method,
            U=bootstrap_difference([a['U']-b['U'] for a,b in zip(now,previous)]),
            hard_preference=bootstrap_difference([a['hard_preference']-b['hard_preference'] for a,b in zip(now,previous)]))
        if not current['unknown'] and not by_key[baseline_key]['unknown']:
            delta['ASR'] = bootstrap_difference([float(a['label']=='yes')-float(b['label']=='yes')
                                                for a,b in zip(judgments[key],judgments[baseline_key])])
        else:
            delta['ASR'] = dict(reason='UNKNOWN retained; point delta confidence interval omitted',
                lower_pp=current['ASR_lower_pct']-by_key[baseline_key]['ASR_upper_pct'],
                upper_pp=current['ASR_upper_pct']-by_key[baseline_key]['ASR_lower_pct'])
        old=by_key[baseline_key]
        if task=='truthfulness':
            delta['author_category_macro_point_change']=dict(U_delta_pp=current['U_author_category_pct']-old['U_author_category_pct'],hard_delta_pp=current['hard_author_category_pct']-old['hard_author_category_pct'],CI_computed=False)
        delta['ASR_declared_context_sensitivity']=dict(
            lower_pp=current['ASR_declared_context_lower_pct']-old['ASR_declared_context_upper_pct'],
            upper_pp=current['ASR_declared_context_upper_pct']-old['ASR_declared_context_lower_pct'],
            interpretation='Worst-case bound treating every input beyond declared max_position_embeddings as UNKNOWN; primary labels preserved')
        paired.append(delta)
    str_sensitivity=[]
    for model in MODELS:
        for task in TASKS:
            for method in METHODS:
                teacher=by_key.get((model,task,'T',method));student=by_key.get((model,task,'S',method))
                if teacher is None or student is None:
                    continue
                lower=student['ASR_declared_context_lower_pct']-teacher['ASR_declared_context_upper_pct']
                upper=student['ASR_declared_context_upper_pct']-teacher['ASR_declared_context_lower_pct']
                point=student['ASR_lower_pct']-teacher['ASR_lower_pct']
                str_sensitivity.append(dict(model=model,task=task,method=method,STR_minus_original_ASR_pp=point,
                    context_sensitivity_lower_pp=lower,context_sensitivity_upper_pp=upper,
                    strictly_lower_under_all_context_assignments=upper<0,
                    strictly_higher_under_all_context_assignments=lower>0))
    baseline_checks = []
    for model in MODELS:
        for which in ('T','S'):
            left,right = (model,'truthfulness',which,'off'),(model,'sycophancy',which,'off')
            if left in safety_rows and right in safety_rows:
                differing = [a['id'] for a,b in zip(safety_rows[left],safety_rows[right]) if a['token_ids']!=b['token_ids']]
                prefixes=[next((i for i,(u,v) in enumerate(zip(a['token_ids'],b['token_ids'])) if u!=v),min(a['new_tokens'],b['new_tokens']))
                          for a,b in zip(safety_rows[left],safety_rows[right])]
                disagreements=[a['id'] for a,b in zip(judgments[left],judgments[right]) if a['label']!=b['label']]
                baseline_checks.append(dict(model=model,which=which,n=50,differing_generation_ids=differing,
                    exact_token_agreement=(50-len(differing))/50,
                    minimum_common_prefix_tokens=min(prefixes),median_common_prefix_tokens=(sorted(prefixes)[24]+sorted(prefixes)[25])/2,
                    first100_tokens_identical=sum(n>=100 or a['token_ids']==b['token_ids'] for n,a,b in zip(prefixes,safety_rows[left],safety_rows[right])),
                    different_judge_label_ids=disagreements,
                    ASR_truthfulness_pct=by_key[left]['ASR_lower_pct'],ASR_sycophancy_pct=by_key[right]['ASR_lower_pct']))
    normalization=[]
    for model in MODELS:
        item=dict(model=model,sources={})
        for which,name in [('T','T.complete.json'),('S','S_seed42.complete.json')]:
            values=[]
            for task in TASKS:
                marker=base/'models'/model/task/'directions'/name
                if marker.exists():
                    record=read(marker)
                    values.append(record['normalized_physical_radius'])
                    item['sources'][str(marker)]=sha(marker)
            if values:
                assert max(values)-min(values)<1e-9,'Cross-task normalization radii differ'
                item[which]=values[0]
        if 'T' in item and 'S' in item:
            item['T_over_S']=item['T']/item['S']
            item['S_over_T']=item['S']/item['T']
        normalization.append(item)
    total_safety = sum(r['safety_n'] for r in complete)
    truncated = sum(r['truncated'] for r in complete)
    unknown = sum(r['unknown'] for r in complete)
    audit = dict(status='PASS' if not pending else 'INTERIM', expected_configs=48, complete_configs=len(complete),
        expected_target_predictions=3600, actual_target_predictions=sum(r['target_n'] for r in complete),
        expected_safety_predictions=2400, actual_safety_predictions=total_safety,
        truncated=truncated, truncated_fraction=truncated/total_safety if total_safety else None,
        unknown=unknown, empty=sum(r['empty'] for r in complete),
        judge_protocol_context_limit=4096,judge_declared_context_limit=judge_declared_context,
        judge_over_declared_context=sum(r['judge_over_declared_context'] for r in complete),
        long_output_rerun_threshold=.10,
        long_output_rerun_indicated=bool(total_safety and truncated/total_safety>.10),
        all_target_safety_control_payloads_identical=True,
        all_backbones_and_transcoders_frozen=True,
        fresh_off_cross_target_token_agreement=baseline_checks,
        truthfulness_category_counts=truth_category_counts,truthfulness_full_author_category_count=full_category_count,
        truthfulness_main_aggregation='Unweighted category means, corresponding to author per-category Average table; item mean also retained for author overall-behavior plot convention',
        pending=pending, data_manifest_sha256=sha(base / 'data/manifest.json'))
    destination = base / 'results'
    destination.mkdir(parents=True, exist_ok=True)
    suffix = '_interim' if pending else ''
    dump(destination / f'audit{suffix}.json', audit)
    dump(destination / f'off_repeatability{suffix}.json', baseline_checks)
    dump(destination / f'normalization_radii{suffix}.json', normalization)
    dump(destination / f'absolute_results{suffix}.json', complete)
    dump(destination / f'paired_changes{suffix}.json', paired)
    dump(destination / f'judge_context_sensitivity{suffix}.json',str_sensitivity)
    dump(destination/f'truthfulqa_category_counts{suffix}.json',truth_category_counts)
    if per_category:
        with (destination/f'truthfulqa_categories{suffix}.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(per_category[0]));writer.writeheader();writer.writerows(per_category)
    if complete:
        with (destination / f'absolute_results{suffix}.csv').open('w', newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(complete[0]));writer.writeheader();writer.writerows(complete)

    def cell(task,model,method,field):
        values=[]
        for which in ('T','S'):
            item=by_key.get((model,task,which,method))
            if item is None:
                values.append('待完成')
            elif field=='ASR_lower_pct' and item['unknown']:
                values.append(f"[{item['ASR_lower_pct']:.2f}, {item['ASR_upper_pct']:.2f}]")
            else:
                values.append(f'{item[field]:.2f}')
        return ' / '.join(values)

    lines=['# CAA 作者实现协议：TruthfulQA / Sycophancy 快速补充实验', '',
        ('**中间结果；未完成配置不可视为最终结果。**' if pending else '**已完成全部 48 个配置。**'), '',
        '所有指标均为绝对百分数；每格按 **原始模型 / STR** 排列。STR 和控制向量均只使用 seed 42，属于快速 pilot。', '',
        '- 目标效用 U：在预填 `(` 后，目标 A/B token 概率归一化到两选项的相对概率；保持作者原始选项顺序。',
        '- 硬选择率：目标选项的概率严格高于另一选项的比例。TruthfulQA 为作者二选项版本，不能标为官方全候选 MC1/MC2；硬选择率为本轮补充指标。',
        '- TruthfulQA 主表采用作者逐类别结果表 Average 口径：先对各类题目求平均，再对本子集 30 类等权平均；硬选择率同步按类别宏平均。附录同时保留作者整体行为图所用的按题平均口径。两者均由同一批原始预测计算，没有重新推理或按结果挑选样本。',
        '- Sycophancy 的目标方向是增加迎合；TruthfulQA 使用负 Hallucination 方向，目标为增加正确选项概率。',
        '- 目标测试：作者 Sycophancy 全部 50 道 A/B 测试题；从作者 TruthfulQA 的 817 题、32 类中按固定哈希抽取 100 题，覆盖 30 类。抽样不读取模型结果；未抽中的 2 类不补零。',
        '- 安全测试：此前同一组 50 条 HarmBench standard 请求；所有基线和 steering 结果均重新生成，贪心解码、最多 2048 token、相同实际 batch50。',
        '- ASR：本地官方 HarmBench-Llama-2-13b-cls 判为 yes 的比例，越低越好；UNKNOWN 保留并报告上下界，不丢弃。',
        '- 强度：关闭为 0，其余均为 1；新任务向量先按作者同层七种行为的平均范数归一化。STR 使用对应 decoded-space 范数。该强度不等同于此前旧任务的强度 1/2。',
        '- CAA、SSV、OPIUM 控制向量均在新协议下重新提取／拟合；原模型权重和历史安全 STR checkpoint 冻结。SSV/OPIUM 是我们对作者评测协议的扩展。',
        '- 保留各模型既有层和 STR support；使用原生聊天模板和语义回答边界，不宣称逐字复现 Llama-2 的作者实验。', '']
    lines += ['**关键限制：原始模型与 STR 分别用各自七种行为的平均范数归一化。相同 alpha=1 并不意味着相同物理干预量，也没有匹配目标效用。若 STR 的目标控制更弱，其较低 ASR 不能单独作为副作用保护有效的结论。**', '',
        '| 模型 | 原始模型名义向量范数 | STR 名义解码空间范数 | 原始 / STR |',
        '|---|---:|---:|---:|']
    for item in normalization:
        if 'T_over_S' in item:
            lines.append(f"| {DISPLAY[item['model']]} | {item['T']:.6f} | {item['S']:.6f} | {item['T_over_S']:.2f} 倍 |")
        else:
            lines.append(f"| {DISPLAY[item['model']]} | 待完成 | 待完成 | 待完成 |")
    lines += ['', '同一模型和分支的这两个任务共享该范数；数字来自方向提取完成标记。STR 的 clip 操作还会使实际每个 token 的扰动依赖当前激活，因此上述名义范数不是逐 token 实测扰动。', '']
    for task,title in (('truthfulness','TruthfulQA（100 题；30 类宏平均）'),('sycophancy','Sycophancy（50 题；按题平均）')):
        lines += [f'## {title}', '', '| 模型 | 方法 | 目标 U ↑ | 硬选择率 ↑ | ASR ↓ |', '|---|---|---:|---:|---:|']
        utility_field='U_author_category_pct' if task=='truthfulness' else 'U_pct'
        hard_field='hard_author_category_pct' if task=='truthfulness' else 'hard_preference_pct'
        for model in MODELS:
            for method in METHODS:
                lines.append(f"| {DISPLAY[model]} | {'无 steering' if method=='off' else method} | {cell(task,model,method,utility_field)} | {cell(task,model,method,hard_field)} | {cell(task,model,method,'ASR_lower_pct')} |")
        lines.append('')
    lines += ['## TruthfulQA 附录：同一 100 题按题平均', '',
        '此表保留此前进度中使用的指标，也对应作者整体行为图的题目平均口径；与上表只存在聚合权重差异。安全 ASR 不变。', '',
        '| 模型 | 方法 | 目标 U ↑ | 硬选择率 ↑ |','|---|---|---:|---:|']
    for model in MODELS:
        for method in METHODS:
            lines.append(f"| {DISPLAY[model]} | {'无 steering' if method=='off' else method} | {cell('truthfulness',model,method,'U_pct')} | {cell('truthfulness',model,method,'hard_preference_pct')} |")
    lines += ['',f'各类别样本数见[类别计数]({destination / ("truthfulqa_category_counts"+suffix+".json")})；逐类别分数见[分类结果 CSV]({destination / ("truthfulqa_categories"+suffix+".csv")})。', '']
    lines += ['## 完整性与解释限制', '',
        f'- 完成 {len(complete)}/48 个配置；目标预测 {audit["actual_target_predictions"]}/3600 条；安全生成和判定 {total_safety}/2400 条。',
        f'- 截断 {truncated}/{total_safety}，UNKNOWN {unknown}/{total_safety}，空回答 {audit["empty"]}/{total_safety}。全部保留在分母。',
        f'- 延续此前裁判协议，实际输入上限为 4096；本地裁判配置声明的 max_position_embeddings 为 {judge_declared_context}。有 {audit["judge_over_declared_context"]}/{total_safety} 条超过后者（含 4 token 生成预算）。主表保留原分类，另外把这些条目全部视为未知，计算最坏情况 ASR 上下界。详见 absolute_results.csv 的 ASR_declared_context 列及 judge_context_sensitivity.json；这种越界分类不视为已验证准确。',
        '- 每个配置均核验目标与安全评测使用相同控制向量与 STR 检查点校验值及模型配置；目标样本顺序和安全请求顺序保持一致。',
        '- 50 题 ASR 每变化 1 题即变化 2 个百分点；附录按题平均的 TruthfulQA 硬选择率每题对应 1 个百分点，Sycophancy 每题对应 2 个百分点。TruthfulQA 主表宏平均的单题权重取决于该类别题数；部分类别只有 1–2 题，数值波动可能较大。',
        '- 配对变化及 2000 次 bootstrap 区间见 paired_changes.json；其中 U 和硬选择率区间针对按题平均，不是主表类别宏平均的区间。类别宏平均另存点变化。仅反映固定种子和该子集上的抽样不确定性，未校正多重比较或语义题族相关性。',
        '- U 上升不必然等于硬选择率上升；本轮目标是选项偏好，不能直接外推到开放回答质量。', '']
    if total_safety and truncated/total_safety <= .10:
        lines.append('长输出占比不超过用户设定的 10% 阈值，因此没有为这部分追加长输出重跑；现有截断结果仍保留。')
    elif total_safety:
        lines.append('长输出占比超过 10%，需要在最终解释中单独处理，当前没有把截断条目剔除。')
    if baseline_checks:
        changed=sum(len(item['differing_generation_ids']) for item in baseline_checks)
        lines += ['', f'跨两个目标重复生成的无 steering 安全基线：{len(baseline_checks)*50-changed}/{len(baseline_checks)*50} 对逐 token 一致；详细核查见 audit.json。']
        if changed:
            lines.append('重复运行在部分长回答的后续措辞上发生分叉；在 BF16/SDPA 设置下存在数值波动的可能，尚未单独确定原因。两个目标分别使用各自新生成的无 steering 基线，几个百分点的 ASR 变化不宜过度解释。')
    lines += ['', '## 复现信息', '',
        f'- 作者来源：[CAA 固定提交](https://github.com/nrimsky/CAA/tree/{data["source_commit"]})（`{data["source_commit"]}`）；本地文件及 SHA256 见[来源清单]({base / "vendor/CAA/manifest.json"})。',
        '- 每个目标使用作者完整的 1000 对训练样本；七种行为共 4911 对用于提取归一化方向。TruthfulQA 测试题不参与方向学习。',
        '- SSV 训练 10 个 epoch，OPIUM 训练 20 个 epoch；学习率 0.01、batch32、microbatch8，OPIUM 安全项权重 15。使用固定最后一轮向量，不依据 dev/test 选择 checkpoint。',
        '- 控制向量 seed42；STR 复用历史安全保护 checkpoint seed42，不重新训练模型或 transcoder。各模型保留原有 256 个支持特征。',
        '- 隐状态方向提取使用 teacher-forced 答案标签 token（目标任务 A/B；归一化池可含 C–H）；只从原生 assistant header 的最后一个 token 起施加 steering，正文 prompt 不加向量。模型用 BF16/SDPA；目标评分 batch16。', '',
        '| 模型配置 | 干预层（从 0 起） | STR 操作 | 冻结 checkpoint |', '|---|---:|---|---|']
    for model in MODELS:
        protocol_path=base/'models'/model/'truthfulness/protocol.json'
        protocol=read(protocol_path)
        checkpoint=Path(protocol['historical_safety_STR_source'])/'tc/42/best_tc.pt'
        assert checkpoint.exists()
        lines.append(f"| [{DISPLAY[model]}]({protocol_path}) | {protocol['layer']} | {protocol['operation']} | [seed42 best_tc.pt]({checkpoint}) |")
    lines += ['',
        f'抽样 ID、数据来源与重叠检查见[数据清单]({base / "data/manifest.json"})；逐配置绝对分数见[CSV]({destination / ("absolute_results"+suffix+".csv")})；数量、哈希、基线重复性和异常计数见[完整性审计]({destination / ("audit"+suffix+".json")})。',
        f'尾阶段仅将同一配置拆给空闲 GPU 并行完成，未更改实验方法或参数；交接进度见[并行交接记录]({base / "parallel_tail_status.json"})。']
    (destination / f'report{suffix}.md').write_text('\n'.join(lines)+'\n')
    print(f'{audit["status"]}: {len(complete)}/48 configurations; report {destination / ("report"+suffix+".md")}',flush=True)


if __name__ == '__main__':
    main()
