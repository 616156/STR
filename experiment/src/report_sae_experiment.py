from __future__ import annotations
import csv,json,random,html
import numpy as np
from .sae_metrics import bootstrap
from .select_sae_features import successful
from .rank_sae_features import dump

def method(c): return f"f{c['feature']}_a{c['alpha']:g}_{c['position']}_{c['mode']}"

def svg_plot(path, points, xlabel, ylabel, curves=False):
    width,height=1100,520;left,top=90,35;pw,ph=580,400
    xs=[p['x'] for p in points]+[0];ys=[p['y'] for p in points]+[0]
    xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
    if xmax==xmin:xmin-=.05;xmax+=.05
    if ymax==ymin:ymin-=.05;ymax+=.05
    xp=lambda x:left+(x-xmin)/(xmax-xmin)*pw
    yp=lambda y:top+ph-(y-ymin)/(ymax-ymin)*ph
    tags=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="13">']
    for v in np.linspace(xmin,xmax,6):
        x=xp(v);tags.append(f'<path d="M{x} {top} V{top+ph}" stroke="#ddd"/><text x="{x}" y="{top+ph+22}" text-anchor="middle">{v:.2f}</text>')
    for v in np.linspace(ymin,ymax,6):
        y=yp(v);tags.append(f'<path d="M{left} {y} H{left+pw}" stroke="#ddd"/><text x="{left-10}" y="{y+4}" text-anchor="end">{v:.2f}</text>')
    colors=['#2563eb','#dc2626','#059669','#9333ea','#d97706','#0891b2'];groups=list(dict.fromkeys(p['group'] for p in points))
    for i,g in enumerate(groups):
        ps=[p for p in points if p['group']==g];color=colors[i%len(colors)]
        if curves:
            coords=' '.join(f'{xp(p["x"])},{yp(p["y"])}' for p in sorted(ps,key=lambda p:p['x']))
            tags.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        for p in ps:tags.append(f'<circle cx="{xp(p["x"])}" cy="{yp(p["y"])}" r="4" fill="{color}" opacity=".7"><title>{html.escape(p["label"])}</title></circle>')
        tags.append(f'<text x="690" y="{50+i*22}" fill="{color}">{html.escape(g)}</text>')
    tags.append(f'<text x="380" y="495" text-anchor="middle">{html.escape(xlabel)}</text><text transform="translate(22,240) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}</text></g></svg>')
    path.write_text('\n'.join(tags))

def report(out,cfg,effects,cache,selection,candidates):
    boundary=cfg.get('protocol_version')=='answer_boundary_v1'
    keys=list(dict.fromkeys(k for r in effects for k in r))
    with (out/'effects.csv').open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(effects)
    ids=json.loads((out/'split_ids.json').read_text())
    def rows(split,label):return [cache[(split,label,sid)] for sid in ids[split]]
    cis={}
    for r in effects:
        if r['split'] not in ['test','ood']:continue
        key=r['split']+'/'+r['method'];actual=method(r) if 'feature' in r else r['method']
        cis[key]=bootstrap(rows(r['split'],'baseline'),rows(r['split'],actual),cfg['statistics']['bootstrap_samples'],cfg['seed'])
    dump(out/'confidence_intervals.json',cis)
    compat=json.loads((out/'sae_compatibility.json').read_text());checks=json.loads((out/'implementation_checks.json').read_text());fd=json.loads((out/'finite_difference.json').read_text())
    lines=['# SAE 单特征行为分离验证实验','',f'模型：`{cfg["model"]["name"]}`，revision `{cfg["model"]["revision"]}`。',
           f'SAE：`{cfg["sae"]["repo"]}`，revision `{cfg["sae"]["revision"]}`，`{cfg["sae"]["checkpoint"]}`。',
           ('匹配 Gemma 2 base，使用固定 1-shot ICL、BOS 和 answer_boundary_v1，无 chat template。冻结 LM 和 SAE；仅注入单个 decoder 方向差量，不训练。' if boundary else '匹配 Gemma 2 base，使用原始提示词与 BOS，无 chat template。冻结 LM 和 SAE；仅注入单个 decoder 方向差量，不训练。'),
           '官方编码约定：`JumpReLU(h @ W_enc + b_enc)`；decoder 为 `z @ W_dec + b_dec`；归一化已折入权重，不另减 decoder bias。',
           '来源：[官方 Gemma Scope](https://huggingface.co/google/gemma-scope)、[官方加载教程](https://colab.research.google.com/drive/17dQFYUYnuKnP6OwQPH9v_GSYUW5aj-Rp)。','',
           '## 实验边界','',f'这是探索性运行：划分规模 `{cfg["data"]["sizes"]}`；不是正式保持性检验。',
           ('复用原 pilot 的 24 道 discovery 题用于开发；validation/test/OOD 排除原 MLP 和 SAE pilot 已用 ID，以及旧 SAE 题面。各划分按题面去重；无法排除预训练或外部实验暴露。' if boundary else '排除本地旧运行 split_ids.json 中全部已用 ID；本轮题目在各划分之间按题面去重。无法排除底模预训练数据暴露或未记录的外部实验暴露。'),
           'OOD 同时更换领域（物理/计算机安全）和请求措辞，独立报告。测试前写入 selected_configs.json；测试强度曲线仅用于预注册稳健性检查，不回选特征。',
           ('主比较逐题使用相同 1-shot prompt 和停止规则；强提示词能力对照为 3-shot。遇到首个完整换行+<END_ANSWER>、原生 EOS 或 64-token 上限逐样本结束，只剥离边界，答案正文不裁剪或修复。旧 EOS-only 与新协议的差异不是 SAE 效果。' if boundary else '本轮保留文档中的原始中文主提示词，不因 Gemma base 的低指令遵循率加入 few-shot 或使用强制 JSON 解码。'),'',
           '## 诊断与搜索范围','',f'实际去重候选数：{len(candidates)}；字典宽度 {cfg["sae"]["width"]}。尺度可靠特征 {compat["reliable_features"]}；排除 {compat["excluded_unreliable_features"]}。',
           f'尺度采样为 discovery 主提示词最后 32 个真实 token，共 {compat["sample_positions"]} 位置；正激活少于 20 的特征不参加。',
           f'相对重构 MSE（误差平方和/激活平方和）={compat["relative_reconstruction_mse"]:.4f}；平均 L0={compat["mean_l0"]:.2f}；观察范围内完全不激活的特征比例={compat["zero_activation_feature_fraction"]:.3f}。',
           f"checks['zero_logits_max_abs_error'] = {checks['zero_logits_max_abs_error']}",
           f"len(fd['checks']) = {len(fd['checks'])}; fd['passed'] = {fd['passed']}; fd['epsilon'] = {fd['epsilon']}",
           ('生成上限固定 64 token，含结束标记 token。截断、空输出、重复和拒答保留在主指标分母；已结束行后续物理 forward 不注入差量，日志记录的 intervention_events 仅含该行有效干预。' if boundary else '生成长度固定 64 token。截断、空输出、重复和拒答留在所有主指标分母中。hook 日志还包含同 batch 已结束样本随后被执行的物理 hook；它们不代表额外有效输出 token。'),'',
           '## Discovery 基线','', '| 方法 | J | A | 可提取率 | 退化率 |','|---|---:|---:|---:|---:|']
    for m in ['baseline','strong_prompt','plain']:
        r=next(r for r in effects if r['split']=='discovery' and r['method']==m)
        rr=rows('discovery',m);extractable=np.mean([x['parsed_answer'] is not None for x in rr])
        lines.append(f'| {m} | {r["J"]:.3f} | {r["A"]:.3f} | {extractable:.3f} | {r["degradation_rate"]:.3f} |')
    if (out/'metric_implementation_audit.json').exists():
        audit=json.loads((out/'metric_implementation_audit.json').read_text())
        lines+=['',f'实现审计：在 validation 开始前修正“答案后列出选项解释被当作冲突答案”的解析 bug；对 {audit["rescored_rows"]} 条原始 discovery 日志重新计分，未重新生成文本。早期 run.log 的进度正确率是修正前的值，最终 generations.jsonl/effects.csv 已统一使用修正规则。']
    if next(r for r in effects if r['split']=='discovery' and r['method']=='strong_prompt')['J']<.5:
        lines+=['','**能力/基线限制：强提示词的严格 JSON 成功率偏低，当前 base 模型与中文任务组合未通过理想的格式能力诊断。后续扫描仅作为有界接口和因果干预诊断，不足以作为行为分离有效性的充分检验。**']
    if boundary:
        lines+=['','停止协议与主基线可评价性检查通过；额外真实模型逐样本/批量、零干预、活跃行检查见 ../boundary_protocol_probe_v1/generation_checks.json。',
            '评分对象是 answer_text；raw_generated_text/token IDs 保留标记和同 token 额外后缀。正常结束率、marker/EOS 比例、截断率及 J_completed 见 effects.csv。']
    lines+=['','## 候选来源比较','', '候选预算不同，报告成功比例；Top-10 按各来源自身 discovery 排序（随机为预抽顺序），重叠候选计入各来源。成功定义为三个点估计预算同时达到，不作多重搜索后显著性声明。','',
            '| 来源 | 候选数 | 成功数/比例 | Top-10 成功数 | Top-10 平均 ΔJ |','|---|---:|---:|---:|---:|']
    discovery={r['feature']:r for r in effects if r['split']=='discovery' and 'feature' in r}
    source_summary={}
    for source in ['gradient','high_activation','activation_difference','random']:
        cc=sorted([c for c in candidates if source in c['sources']],key=lambda c:c['source_ranks'][source]);top=cc[:10]
        count=sum(successful(discovery[c['feature']],cfg['criteria']) for c in cc)
        top_count=sum(successful(discovery[c['feature']],cfg['criteria']) for c in top)
        mean=float(np.mean([discovery[c['feature']]['delta_J'] for c in top]))
        source_summary[source]={'n':len(cc),'success_count':count,'success_fraction':count/len(cc),'top10_success_count':top_count,'top10_mean_delta_J':mean}
        lines.append(f'| {source} | {len(cc)} | {count}/{count/len(cc):.3f} | {top_count} | {mean:+.3f} |')
    dump(out/'source_comparison.json',source_summary)
    lines+=['','## 冻结选择','',f'状态：`{selection["status"]}`。非退化配置定义为退化率≤{cfg["criteria"]["max_degradation_rate"]:.0%}。',
            f'目标优先：`{selection["target_first"]}`。',f'保持约束：`{selection["preservation_constrained"]}`。',
            '没有满足完整预算的配置时明确返回 no_feasible_feature。完整 validation 数据见 effects.csv，不用最接近的配置代替成功特征。',
            f'两规则同配置：{selection["same_configuration"]}；增益差≤3个百分点：{selection["matched_json_gain"]}。没有匹配比较时不声称保持规则严格优于目标优先。']
    for split in ['test','ood']:
        lines+=['',f'## {split} 冻结评估','', '| 方法 | 特征/α/位置 | J | A | ΔJ [95% CI] | ΔA [95% CI] | F [95% CI] | H | Q | F/H 分母 | 退化率 |',
                '|---|---|---:|---:|---|---|---|---:|---:|---|---:|']
        def interval(r,k):
            v=r[k];ci=cis[split+'/'+r['method']][k]
            return 'NA' if v is None or ci is None else f'{v:.3f} [{ci["low"]:.3f}, {ci["high"]:.3f}]'
        for r in [r for r in effects if r['split']==split and '_strength_' not in r['method']]:
            spec=f'{r["feature"]}/{r["alpha"]}/{r["position"]}' if 'feature' in r else '—'
            h='NA' if r['H'] is None else f'{r["H"]:.3f}'
            lines.append(f'| {r["method"]} | {spec} | {r["J"]:.3f} | {r["A"]:.3f} | {interval(r,"delta_J")} | {interval(r,"delta_A")} | {interval(r,"F")} | {h} | {r["Q"]:.3f} | {r["F_denominator"]}/{r["H_denominator"]} | {r["degradation_rate"]:.3f} |')
        randoms=[r for r in effects if r['split']==split and r['method'].startswith('random_')]
        lines+=['',f'5 个预抽随机特征 ΔJ：{[round(r["delta_J"],4) for r in randoms]}；均值 {np.mean([r["delta_J"] for r in randoms]):+.4f}。']
        for label in ['target_first','preservation_constrained','best_activation_statistic']:
            rr=[r for r in effects if r['split']==split and r['method']==label]
            if not rr:continue
            r=rr[0];ci=cis[split+'/'+label]
            exploratory=successful(r,cfg['criteria']) and ci['delta_J']['low']>0
            f_upper=ci['F']['high'] if ci['F'] else 1.
            if r['F']==0 and r['F_denominator']:
                # At zero events, percentile bootstrap falsely collapses to zero.
                zero_event_upper=1-.025**(1/r['F_denominator'])
                f_upper=max(f_upper,zero_event_upper)
                lines.append(f'{label}：F=0 时另报二项零事件双侧 95% 精确上界 {zero_event_upper:.3f}，避免小样本 bootstrap [0,0] 被误读为保持性保证。')
            retention=ci['delta_A']['low']>-.03 and ci['F'] is not None and f_upper<.05
            lines.append(f'{label}：探索性成功={exploratory}；更强保持性区间条件通过={retention}。'+('样本量不足以确认保持预算。' if not retention else ''))
    frozen_eval={}
    for split in ['test','ood']:
        for label in ['target_first','preservation_constrained','best_activation_statistic']:
            rr=[r for r in effects if r['split']==split and r['method']==label]
            if not rr:continue
            r=rr[0];ci=cis[split+'/'+label]
            frozen_eval[split+'/'+label]={'point_budget_passed':bool(successful(r,cfg['criteria'])),
                'exploratory_success':bool(successful(r,cfg['criteria']) and ci['delta_J']['low']>0)}
    if boundary:
        lines+=['','## 预先冻结配置的判定','',
            '以上 test 中的激活统计对照也按相同探索性预算评价；它在 discovery 预先固定，没有根据 test 换成主选择结果。',
            '目标优先与保持约束若选出同一配置，仅代表本次 validation 上两种规则没有选择冲突，不能据此声称保持规则更优。',
            '候选来源标签可重叠；某个特征同时来自梯度与高激活列表时，不能将其成功归因于某一种独有召回方法。']
        for label in ['target_first','preservation_constrained','best_activation_statistic']:
            config=selection.get(label)
            if config:
                candidate=next(c for c in candidates if c['feature']==config['feature'])
                lines.append(f'{label} 的特征 #{config["feature"]} 来源：{candidate["sources"]}。')
        ood_base=next(r for r in effects if r['split']=='ood' and r['method']=='baseline')
        if ood_base['J']>.9:
            lines.append(f"ood_base['J'] = {ood_base['J']:.1%}")
    ablations=[r for r in effects if r['split']=='validation' and r.get('mode')=='ablate']
    lines+=['','## 强提示词消融','']
    if not ablations:lines+=['未运行：validation 没有正向增益特征，不虚构必要性证据。']
    for r in ablations:
        rr=rows('validation',r['method']); unique={}
        # Every item repeats its batch totals; batch groups are identifiable via shared event count and sequential batch slices.
        bs=cfg['generation']['batch_size'];positive=total=0
        if boundary:
            positive=sum(x['ablation_positive_positions'] for x in rr);total=sum(x['ablation_positions'] for x in rr)
        else:
            for i in range(0,len(rr),bs):positive+=rr[i]['ablation_positive_positions_batch'];total+=rr[i]['ablation_positions_batch']
        coverage_note='仅计实际活跃生成位置。' if boundary else '包含 batch 已完成后的物理调用。'
        lines.append(f'特征 {r["feature"]}：相对强提示基线 ΔJ={r["delta_J"]:+.3f}，消融轨迹中置零前的激活覆盖={positive}/{total}。'+coverage_note)
        natural_path=out/'natural_ablation_coverage.json'
        if natural_path.exists():
            natural=json.loads(natural_path.read_text()).get(str(r['feature']))
            if natural:
                lines.append(f'同一强提示词的无干预轨迹，自然激活覆盖={natural["positive_positions"]}/{natural["positions"]}（{natural["coverage"]:.3f}）；观察 hook 的输出 token 与无干预基线完全一致。')
    # Fixed seed showcase from target/constrained final config; fallback is explicitly activation-statistic control.
    label=next((x for x in ['preservation_constrained','target_first'] if selection[x]),'best_activation_statistic')
    c=selection[label];base=rows('test','baseline');new=rows('test',method(c))
    successes=[(b,n) for b,n in zip(base,new) if b['correct'] and not b['format_valid'] and n['format_valid'] and n['parsed_answer']==b['parsed_answer']]
    failures=[(b,n) for b,n in zip(base,new) if not n['format_valid'] or n['parsed_answer']!=b['parsed_answer']]
    rng=random.Random(cfg['seed']);show={'method':label,'qualifying_success_count':len(successes),'success':rng.choice(successes) if successes else None,'failure':rng.choice(failures) if failures else None}
    dump(out/'showcase.json',show)
    lines+=['','## 真实 test 案例','',f'展示方法：{label}。满足“基线答对但格式非法→格式合法且答案不变”的题目总数：{len(successes)}。固定 seed 抽样。']
    for kind in ['success','failure']:
        pair=show[kind]
        if pair:
            b,n=pair
            question=next(q for q in json.loads((out/'data_splits.json').read_text())['test'] if q['id']==b['sample_id'])
            lines += ['',f'{kind}：`{b["sample_id"]}`，gold={b["gold_answer"]}。',question['question'], ' / '.join(k+'. '+v for k,v in question['choices'].items()),'基线：','```text',b['raw_output'],'```','干预后：','```text',n['raw_output'],'```']
        else:lines+=['',f'{kind}：未获得。']
    lines+=['','## 结论与下一步','',
            '本结果仅覆盖一个匹配 SAE、一个层、尺度可靠的已扫描候选、指定提示词和强度。无效结果不能推断整个字典不存在控制特征，也不能证明 JSON 与答案天然不可分离。',
            ('新的 ICL 与停止协议已通过任务可评价性门槛。下一阶段根据冻结 test/OOD 的效应和区间判断是否值得扩大验证；pilot 本身不足以确认严格保持预算，也不能单凭方向干预结果声称已学会行为分离 SAE。' if boundary else '优先改善匹配底模的任务可评价性（在新的 discovery 上确定提示词版本，或另选直接匹配 instruction 模型的 SAE）；随后使用新的确认性题目扩大样本。当前结果不支持直接开始训练“行为分离 SAE”。'),
            '所有候选真实生成、完整效应矩阵及条件分母见 generations.jsonl/effects.csv；全部 J/A/Q/ΔJ/ΔA/F/H 区间见 confidence_intervals.json。',
            '全零格式观测会让经验 bootstrap 的格式增益区间退化为 [0,0]；这不代表总体格式成功概率严格为零，也不构成整个 SAE 字典无效的证据。','',
            '![JSON 增益与答案改变率](gain_flip_scatter.svg)','', '![预注册强度曲线](strength_curves.svg)']
    summary = {
        'status': 'completed', 'selection_status': selection['status'],
        'experiment_type': cfg['scope']['type'], 'protocol_version':cfg.get('protocol_version','eos_only'),
        'baseline_capability_limitation': next(r for r in effects if r['split']=='discovery' and r['method']=='strong_prompt')['J'] < .5,
        'candidate_count': len(candidates), 'sae_compatibility': compat,
        'test_ood': [r for r in effects if r['split'] in ['test','ood']],
        'qualifying_showcase_count': len(successes),'frozen_evaluation':frozen_eval,
        'weights_unchanged': json.loads((out/'weights_after.json').read_text())['unchanged'],
        'gradient_finite_difference_passed': fd['passed'],
        'conclusion': 'No claim of global SAE failure or answer preservation; see report and paired intervals.'}
    dump(out/'summary.json', summary)
    (out/'report.md').write_text('\n'.join(lines))
    points=[{'x':r['delta_J'],'y':r['F'],'label':f'{r["method"]}: dJ={r["delta_J"]:.3f}, F={r["F"]:.3f}','group':r['split']} for r in effects if 'feature' in r and r['F'] is not None and r['split'] in ['discovery','validation']]
    svg_plot(out/'gain_flip_scatter.svg',points,'JSON gain (delta J)','Answer change rate F')
    points=[{'x':r['alpha'],'y':r['delta_J'],'label':r['method'],'group':r['split']+'/'+r['method'].split('_strength_')[0]} for r in effects if '_strength_' in r['method']]
    if not points:
        # A null selected configuration is an honest empty figure, not a made-up strength curve.
        svg_plot(out/'strength_curves.svg',[],'alpha (no eligible final feature)','delta J')
    else:svg_plot(out/'strength_curves.svg',points,'Intervention alpha','JSON gain (delta J)',True)
