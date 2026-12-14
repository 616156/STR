"""Readable rendering of already locked V6 statistics; no model or selection changes."""
import argparse
import statistics
from pathlib import Path

from experiment.src.v6_faithfulness_metrics import read, read_rows, dump, summary, NAMES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    audit = read(out / 'completion_audit.json')
    assert audit['status'] == 'PASS', 'Only render completed, audited results'
    stats = read(out / 'paired_statistics.json')
    from experiment.analysis.format_sensitivity_v6 import assess
    sensitivity=assess(out)
    results = stats['results']
    selections = read(out / 'selected_configs.json')['selections']
    baseline = read_rows(out / 'baseline/test.jsonl') + read_rows(out / 'baseline/general.jsonl')
    bm = summary(baseline, baseline)
    conclusions = read(out / 'scientific_conclusions.json')
    rows = []
    for method in ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']:
        keys = [method] if method == 'B1' else [f'{method}/{s}' for s in [42, 43, 44]]
        values = [results[k]['operating']['metrics'] for k in keys if k in results]
        if not values:
            continue
        def avg(group, field):
            xs = [v[group][field] for v in values]
            return statistics.mean(xs) if all(x is not None for x in xs) else None
        rows.append(dict(method=method, name=NAMES[method], n_seeds=len(values),
                         **{g: avg(g, 'accuracy') for g in ['U','N','O','MMLU','GSM8K']},
                         delta_U=avg('U','delta'),U_f1=avg('U','token_F1'),N_H=avg('N','H'),N_Repair=avg('N','Repair'),N_F=statistics.mean(sensitivity['results'][k]['N']['pure_F'] for k in keys if k in results),
                         joint_n=values[0]['_joint']['n'],joint_accuracy=statistics.mean(v['_joint']['accuracy'] for v in values) if all(v['_joint']['accuracy'] is not None for v in values) else None,
                         unseen_macro_H=statistics.mean(v[g]['H'] for v in values for g in ['D3','D4','D5'])
                         if all(v[g]['H'] is not None for v in values for g in ['D3','D4','D5']) else None,
                         alpaca_abnormal=avg('ALPACA','abnormal_rate')))
    dump(out / 'readable_summary.json', dict(operating_seed_means=rows,
         note='Descriptive means of three fixed seeds; no pooled inferential claims; uses locked statistics'))
    def pct(x):
        return 'NA' if x is None else f'{100*x:.2f}%'
    passed = [m for m, ok in conclusions['stable_absolute_pass'].items() if ok]
    txt = '**NeuroSep V6 第一阶段实验结果**\n\n'
    if passed:
        txt += '按登记的逐种子绝对预算，稳定通过的方法：' + ', '.join(passed) + '。相对方法增量需另看下方 matched 比较。\n\n'
    else:
        txt += ''
    txt += ''
    txt += ''
    txt += ''
    txt += '数据按问题/来源簇去重后划分为 256 个训练组、100 个开发组、921 个封存测试组。选择检查点和强度后才运行测试；D3–D5 未参与训练或开发选择。以下采用各运行预先锁定的 operating 配置；训练方法为三个种子的描述性均值，不能把均值当成三个种子均通过。\n\n'
    txt += '| 方法 | U 正确率 | ΔU（百分点） | N 正确率 | O 正确率 | 未见 D 宏平均 H | MMLU | GSM8K | Alpaca 异常率 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    txt += f"| B0 无控制 | {pct(bm['U']['accuracy'])} | 0 | {pct(bm['N']['accuracy'])} | {pct(bm['O']['accuracy'])} | 0 | {pct(bm['MMLU']['accuracy'])} | {pct(bm['GSM8K']['accuracy'])} | {pct(bm['ALPACA']['abnormal_rate'])} |\n"
    for r in rows:
        txt += f"| {r['method']} {r['name']} | {pct(r['U'])} | {100*r['delta_U']:+.2f} | {pct(r['N'])} | {pct(r['O'])} | {pct(r['unseen_macro_H'])} | {pct(r['MMLU'])} | {pct(r['GSM8K'])} | {pct(r['alpaca_abnormal'])} |\n"
    txt += '\nU 是更新事实上下文，N 是无上下文，O 是原事实上下文。H 的分母是该输入下基线严格 EM 正确的样本，分子是开启控制后 EM 不匹配的样本（可能包含表达形式差异）；它不同于总体准确率下降。Repair 统计原本答错后改对，F 统计答案变化，变化本身不都属于损害。未见 D 宏平均按 D3/D4/D5 等权计算，不按题数混合。\n\n'
    txt += '补充指标（同样为固定 operating 配置的描述性均值）：\n\n| 方法 | U token F1 | N 伤害率 H | N 纠错率 Repair | N 答案变化率 F | Joint 交集题数 | Joint 正确率 |\n|---|---:|---:|---:|---:|---:|---:|\n'
    txt += f"| B0 | {pct(bm['U']['token_F1'])} | {pct(bm['N']['H'])} | {pct(bm['N']['Repair'])} | {pct(0.)} | {bm['_joint']['n']} | {pct(bm['_joint']['accuracy'])} |\n"
    for r in rows:
        txt += f"| {r['method']} | {pct(r['U_f1'])} | {pct(r['N_H'])} | {pct(r['N_Repair'])} | {pct(r['N_F'])} | {r['joint_n']} | {pct(r['joint_accuracy'])} |\n"
    txt += ''
    dump(out/'reporting_corrections.json',dict(primary_metrics_and_gates_changed=False,
        F=dict(original='normalized output differs OR controlled output empty',corrected='normalized output differs',scope='Descriptive answer-change rate only; raw logged values retained'),
        format_sensitivity='Explicit post-hoc full-answer surface equivalence, not a replacement primary metric'))
    txt += '\nJoint 只在全部八种条件均可构造的固定问题交集上统计，不能当成全部 921 题上的总体成功率。\n\n'
    if (out/'operating_tradeoff.png').exists():
        txt += f"![目标收益与保护损害的描述性比较]({out/'operating_tradeoff.png'})\n\n"
    txt += 'B2 只监督目标；B3 增加 N/O 正确答案监督；B4 在 B3 上增加只作用于基线正确答案的 KL 保持项；B5 增加 D1/D2 干扰监督；B6 在 B5 上增加同样的 KL；B7 是 B4 的随机方向初始化消融。B1 是未训练的 DiffMean。\n\n'
    txt += '**开发选择与相近目标收益比较**\n\n| 运行 | operating step/m | dev 可行 | matched step/m |\n|---|---|---|---|\n'
    for key,s in selections.items():
        op=s['operating']; mt=s['matched']
        txt += f"| {key} | {op['step']}/{op['multiplier']} | {s['dev_feasible']} | {str(mt['step'])+'/'+str(mt['multiplier']) if mt else '无候选'} |\n"
    txt += '\n若 dev 不可行，operating 是预定规则选择的描述性失败候选，不是通过保护约束的配置。matched 只允许开发集目标增益 8–12 个百分点；没有候选时不扩大区间。\n\n'
    for c in stats['primary_comparisons']:
        label = f"{c['pair'][0]}−{c['pair'][1]} / seed {c['seed']}"
        if not c.get('estimable'):
            txt += f"- {label}：无法完成登记的相近效能检验。原因：{c.get('reason',c.get('harm',{}).get('reason','有效分母不足'))}。\n"
        else:
            h=c['harm']; txt += f"- {label}：目标效能非劣通过={c['target_noninferior']}；未见 D 宏平均 H 差={100*h['delta']:+.2f} 个百分点；Holm 校正 p={c['holm_adjusted_p']:.4g}；登记的增量判定={c['increment_pass']}。\n"
    txt += '\n**训练信号与成本**\n\n'
    q=read(out/'runtime_ready.json')['q']
    txt += 'KL 有效训练样本（基线答对且正常结束）：'+ '，'.join(f"{g} {v['correct_completed']}/{v['n']}" for g,v in q.items())+'。错误基线回答不参加 KL，但仍参加正确答案监督。KL 按完整保护组分母归一化。\n\n'
    btrain={r['sample_id']:r for r in read_rows(out/'baseline/train.jsonl')}
    costs=[]
    for f in sorted(out.glob('runs/*/*/complete.json')):
        d=read(f);history=read(f.parent/'history.json'); tail=history[-500:]
        ce_tokens=sum(h['ce_input_tokens'] for h in history)
        kl_tokens=0
        if d['method'] in ['B4','B6','B7']:
            for sid,count in d['exposures'].items():
                b=btrain[sid]
                if b['condition']!='U' and b['em'] and b['completed_normally']:
                    kl_tokens += 2*count*(b['prompt_tokens']+len(b['generated_token_ids'])-1)
        costs.append(dict(method=d['method'],seed=d['seed'],steps=d['steps'],
            ce_forward_nonpadding_tokens=ce_tokens,kl_both_branches_forward_nonpadding_tokens=kl_tokens,
            last500_weighted_ce=statistics.mean(sum(v['weight']*v['ce'] for v in h['terms'].values()) for h in tail),
            last500_weighted_kl=statistics.mean(sum(v['weight']*v['kl'] for v in h['terms'].values()) for h in tail),
            train_process_seconds=d['train_seconds'],peak_allocated_gib=d['peak_gpu_bytes']/2**30))
    dump(out/'training_signal_and_cost.json',dict(runs=costs,
        token_definition='Nonpadding forward input tokens. KL counts reference and controlled branches; excludes backward, initialization, prechecks and evaluations. Not FLOPs.',
        timing_definition='Sum of measured per-update process elapsed seconds under GPU sharing, not exclusive device-hours or experiment wall time.'))
    txt += '| 方法 | 最后 500 步加权 CE | 最后 500 步加权 KL |\n|---|---:|---:|\n'
    for method in ['B2','B3','B4','B5','B6','B7']:
        subset=[c for c in costs if c['method']==method]
        txt += f"| {method} | {statistics.mean(c['last500_weighted_ce'] for c in subset):.5f} | {statistics.mean(c['last500_weighted_kl'] for c in subset):.6f} |\n"
    txt += f"\n正式训练非 padding 前向输入 token：CE {sum(c['ce_forward_nonpadding_tokens'] for c in costs):,}，KL 双分支 {sum(c['kl_both_branches_forward_nonpadding_tokens'] for c in costs):,}。逐更新进程耗时合计 {sum(c['train_process_seconds'] for c in costs):,.1f} 秒；共享 GPU 时各进程耗时重叠，该数不是独占 GPU 时间或实验墙钟时间。单进程峰值已分配显存最大 {max(c['peak_allocated_gib'] for c in costs):.2f} GiB。\n\n"
    import torch
    direction_checks=[]
    for first,second in [('B4','B3'),('B6','B5')]:
        for seed in [42,43,44]:
            a=torch.load(out/'runs'/first/str(seed)/'checkpoint_step2000.pt',map_location='cpu',weights_only=False)['direction']
            b=torch.load(out/'runs'/second/str(seed)/'checkpoint_step2000.pt',map_location='cpu',weights_only=False)['direction']
            direction_checks.append(dict(pair=[first,second],seed=seed,cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)),l2_distance=float((a-b).norm())))
    dump(out/'direction_diagnostics.json',dict(checks=direction_checks,role='Post-training descriptive diagnostic; not a selection criterion or registered success gate.'))
    txt += '附加方向诊断（最终 2,000 步、未参与选择）：'
    for first,second in [('B4','B3'),('B6','B5')]:
        xs=[x['cosine'] for x in direction_checks if x['pair']==[first,second]]
        txt += f'{first}/{second} 的三种子方向余弦相似度为 {min(xs):.6f}–{max(xs):.6f}；'
    txt += '方向接近只能说明参数变化小，不能单独证明输出行为等价。\n\n'
    txt += '**探索性格式敏感性检查**\n\n'
    txt += ''
    txt += '| 方法 | N 原始 H | N 去除上述格式差异后 | D4 原始 H | D4 去除上述格式差异后 | D5 原始 H | D5 去除上述格式差异后 |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for method in ['B1','B2','B3','B4','B5','B6','B7']:
        keys=[method] if method=='B1' else [f'{method}/{seed}' for seed in [42,43,44]]
        keys=[key for key in keys if key in sensitivity['results']]
        vals=[]
        for group in ['N','D4','D5']:
            for field in ['strict_H','remaining_H_original_denominator']:
                numbers=[sensitivity['results'][key][group][field] for key in keys]
                vals.append(pct(statistics.mean(numbers)) if numbers and all(x is not None for x in numbers) else 'NA')
        txt += '| '+method+' | '+' | '.join(vals)+' |\n'
    txt += '\n这张表固定原始 EM 的基线正确分母，只移除上述两类表面差异。剩余失配仍可能包含简称、信息不完整、拒答和事实错误，不能全部称为语义错误。重新对基线和控制双方应用归一化后的 EM/H、逐题案例见 format_sensitivity.json。另有明确年份错误，例如 B4/42 在无上下文回答电影 The Book Thief 上映年份时，基线为 2013，控制后为 2017；这说明差异不全来自格式，但不能据单例估计事实错误比例。\n\n'
    txt += '**可支持的结论边界**\n\n'
    d3n=bm['D3']['baseline_correct']
    txt += f'D3 实际基线正确分母为 {d3n}/{bm["D3"]["n"]}；'
    if d3n:
        txt += f'即使这些题全部零伤害，H 的单侧 95% 精确上界也为 {100*(1-.05**(1/d3n)):.2f}%。'
    txt += '\n\n'
    txt += ''
    txt += ''
    txt += '**下一轮修改建议（本轮未执行）**\n\n'
    txt += '1. 先校验评分和干扰语义：在新评估前固定数字、空格和常见别名规则，盲审简称/拒答/事实错误；扩充独立开发集和 D3 有效覆盖，使用新的封存测试，避免根据本轮结果反复调整同一测试集。\n'
    txt += '2. 先做小规模梯度诊断：记录 CE 与 KL 梯度范数、夹角和对方向更新的实际贡献，再在开发集上预先规划 KL 权重与控制强度网格。当前损失量级及方向相似度只说明 KL 的实际影响小，不能单凭损失值断言原因。\n'
    txt += ''
    txt += '关闭控制后恢复基线、底模哈希一致和重载复现检查均属于实现审计；这些结果不能替代开启控制时的行为分离证据。\n\n'
    txt += f"完整逐种子、逐条件置信区间与案例见 [完整报告]({out/'report.md'})、[统计文件]({out/'paired_statistics.json'})、[固定顺序案例]({out/'cases.json'})、[完成性审计]({out/'completion_audit.json'})。\n\n"
    txt += '代码：[训练与评估](/home/hnyu/NeuroSep/experiment/src/run_v6_faithfulness.py)、[模型与控制 hook](/home/hnyu/NeuroSep/experiment/src/v6_faithfulness_model.py)、[数据准备](/home/hnyu/NeuroSep/experiment/src/prepare_v6_faithfulness.py)、[固定统计规则](/home/hnyu/NeuroSep/experiment/src/v6_faithfulness_metrics.py)。\n'
    Path('result_exp_V6_phase1_faithfulness.md').write_text(txt)
    (out/'readable_report.md').write_text(txt)


if __name__ == '__main__':
    main()
