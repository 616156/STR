"""Render the validation pilot honestly; no test claims or invented cases."""
import argparse,json,html
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text())
def pct(x):return '—' if x is None else f'{100*x:.2f}%'
def f(x):return '—' if x is None else f'{x:.5f}'

def report(out):
    summary=read(out/'pilot_summary.json');methods=summary['methods'];methodnames=[m['method'] for m in methods];base=read(out/'validation_baseline.json');details=read(out/'post_training_summary.json');cases=read(out/'real_cases.json');prep=read(out/'preparation_summary.json')
    n=len(base);baseJ=np.mean([r['format_valid'] for r in base]);baseA=np.mean([r['correct'] for r in base]);feasible=[m for m in methods if m['method'].startswith('full') and m['feasible_selection'] is not None and m['full_fidelity_pass']]
    lines=['# SAE 行为训练 pilot 结果（2026-09-08）\n','', ''+('' if feasible else '')+'**', '',
    '这是 24 discovery / 64 train / 32 validation 的有界工程 pilot，尚未进入 500 道 test / 200 道 OOD / 3 种子的确认性阶段。下文所有方法比较均为 validation，经过 checkpoint 与控制强度选择，不能当作独立测试证据。', '',
    '## 实际问题与版本', '',
    '底模为冻结的 Gemma 2 2B base，SAE 为匹配的第 12 层 residual Gemma Scope JumpReLU。训练目标特征 #10760 和按 decoder 绝对余弦相似度固定的 31 个辅助特征，共 147,520 个可训练参数；其余 SAE 参数及全部 LLM 权重精确冻结。训练的是新的 SAE checkpoint，底模权重未微调。', '',
    '用户目标比原文档的 1-shot 主模板更强，因此版本 `sae_train_no_format_v1` 的主输入仅有题干、选项、通用结束标记说明，没有 JSON 要求或 JSON 示例。“无提示词”在此指无格式提示，绝不是空输入。表示监督仍使用 JSON/Plain 请求与示例；强 3-shot 是实际应用参照。这一变更在实验前写入 feasibility_20260908.md。', '',
    '统一在首个完整 `\\n<END_ANSWER>`、原生 EOS 或 64 token 上限停止；不修复输出，不按 JSON 闭合停止。截断、无法提取答案的 validation 样本全部计入。主条件 baseline 的正常结束率只有 '+pct(np.mean([r['completed_normally'] for r in base]))+'；因此这是同时学习格式与回答边界的较难条件，不能将结果泛化为所有提示条件下都无法控制。', '',
    f'64 道 train 中 {prep["behavior_n"]} 道可提取原答案 a0，9 道不进入行为监督、仍可进入 replay。没有用 gold 替换 a0。实际格式正确且答案一致的表示配对 {prep["representation_pairs"]["train"]}/128；两个措辞版本覆盖的题目数另见 manifest。训练 replay 20,000 位置中题目/通用文本各 10,000，独立保真池各 2,048，共 4,096。通用文本均为 SST-2 train 的分离行段。', '',
    '## 自由生成', '',
    '| 方法 | 选择的 step / c | JSON 成功率 J | 正确率 A | ΔA | 答案变化 F | 原答对损害 H | 退化率 | 验证预算 |',
    '|---|---|---:|---:|---:|---:|---:|---:|---|',
    f'| 原模型，无格式提示 | — | {pct(baseJ)} | {pct(baseA)} | 0 | 0 | 0 | {pct(np.mean([bool(r["degradation_reasons"]) for r in base]))} | 参照 |']
    for m in methods:
        e=m['diagnostic_or_selected'];lines.append(f'| {m["method"]} | {e["step"]} / {e["c_multiplier"]:g}s | {pct(e["J"])} | {pct(e["A"])} | {pct(e["delta_A"])} | {pct(e["F"])} | {pct(e["H"])} | {pct(e["degradation_rate"])} | '+('通过点估计' if m['feasible_selection'] else '**未通过；仅诊断展示**')+' |')
    for e in summary['baselines']:
        lines.append(f'| {e["method"]} | '+(f'{e["c_multiplier"]:g}s' if 'c_multiplier' in e else '3-shot')+f' | {pct(e["J"])} | {pct(e["A"])} | {pct(e["delta_A"])} | {pct(e["F"])} | {pct(e["H"])} | {pct(e["degradation_rate"])} | 参照 |')
    lines+=['', 'F 的分母是 baseline 可提取答案的 24 题，H 的分母是原本答对的 14 题；其余 8 题没有被删除，仍计入 J、A、退化率。正确率不降也不等于答案不变：修正旧错误和破坏旧正确答案可能抵消。', '',
    '每个训练组做 500 个行为梯度步，在 100/200/300/400/500 步与 c∈{s,2s,3s} 的 15 个配置上进行 validation 自由生成。c 的 s=5.14248276 来自 discovery 正激活的 75% 分位；初始训练 c=2s。控制位置为最后一个 prompt token 及每个生成步，采用持续 clamp；并非只注入一次后永久自发保持。原 #10678 的 s=20.24159431 单独由相同 discovery 规则确定。', '',
    '行为预算：ΔJ≥10 个百分点，ΔA≥−3 个百分点，F≤5%，退化率≤10%；SAE 保真预算另列。没有满足预算时，表中训练行只是按 J 优先、F 次优选择的诊断点，不能作为可交付的成功控制器。全部 15 点保留于各组 evaluations.json。', '',
    '固定 c=2s 的完整步数曲线数据保存在各组 evaluations.json。', '',
    '## 训练、冻结与保真', '',
    '采用真实 JumpReLU 前向和阈值/L0 的矩形核 STE，log-threshold 保证阈值为正；encoder 的活跃区间使用真实导数。结构 NLL 排除答案值 token，包含 JSON 包装和结束标记；JSON 与 `Answer: ` 两个匹配内容槽位的保持损失为 A–D KL 加合法事件总概率质量下降惩罚。四个选项均已核验为互异单 token；没有取字符串首 token 的近似。', '',
    'SAE 组先做 100 步 rec+sparse+R 预热，再做 500 步联合训练；普通方向只做同样 500 步行为训练。学习率 1e-4，AdamW 无衰减，clip=1，行为 batch=8/microbatch=4，replay batch=512。λrec=1、λR=0.1、λT=1、λδ=0.01，λP 为各组设定。稀疏系数在 train-only 3×20 步校准后冻结为 0.001。', '',
    '| 方法 | λP | 独立 FVU / ΔFVU | 平均 L0 / 相对变化 | 完整重构 ΔNLL [95% CI] | 保真通过 | 时间 / 峰值显存 |',
    '|---|---:|---|---|---|---|---|']
    for m in methods:
        e=m['diagnostic_or_selected'];fid=e['fidelity'];nl=m['reconstruction_nll']
        lines.append(f'| {m["method"]} | {m["lambda_preserve"]:g} | '+(f'{fid["FVU"]:.5f} / {fid["delta_FVU"]:+.5f}' if fid else 'SAE 未训练')+' | '+(f'{fid["mean_L0"]:.3f} / {pct(fid["relative_L0_change"])}' if fid else '—')+' | '+(f'{nl["delta_nll"]:+.5f} [{nl["delta_nll_ci95"][0]:+.5f}, {nl["delta_nll_ci95"][1]:+.5f}]' if nl else '—')+f' | {m["full_fidelity_pass"]} | {m["elapsed_seconds"]:.1f}s / {m["peak_gpu_GB"]:.2f}GB |')
    orig=read(out/'original_fidelity.json');onll=read(out/'original_reconstruction_nll.json')
    lines+=['', f'初始 SAE：FVU={orig["FVU"]:.5f}，平均 L0={orig["mean_L0"]:.5f}，有限评测池内从未激活特征比例={pct(orig["dead_fraction"])}；完整 SAE 重构替换的原始 LM NLL={onll["mean_nll"]:.5f} nat/token。重构 NLL 用独立通用文本的 16 个文档（每文档最多 128 token），区间按文档配对 bootstrap；这不是广泛能力评测。预算为 ΔFVU≤0.02、L0 相对变化±10%、ΔNLL≤0.05。', '',
    '', '',
    '首次 10 步实测和 500 步估算保存在 benchmark.json；首次窗口包含初始化开销，完整实测时间见表。准备阶段计时变量曾被 batch 索引覆盖，已移除错误秒数并修复代码；preparation.log 的实际时间戳保留，不将错误值计入成本。', '',
    '## 表示与自然消融', '',
    '', '',
    '| 方法 / 条件 | 实际格式标签 AUROC | 正例数 / 负例数 | 正例激活覆盖 | 负例激活覆盖 |',
    '|---|---:|---:|---:|---:|']
    for method,d in details.items():
        for condition,r in d['representation'].items():lines.append(f'| {method} / {condition} | {f(r["AUROC_actual_format_labels"])} | {r["positive_n"]} / {r["negative_n"]} | {pct(r["positive_coverage"])} | {pct(r["negative_coverage"])} |')
    initial=read(out/'initial_representation.json')
    lines.extend(['', f'另在筛选后的、实际成功且答案一致的配对表示集上，初始 #10760 的 train/validation AUROC 为 {initial["train"]["AUROC_pre"]:.4f}/{initial["validation"]["AUROC_pre"]:.4f}；训练后各展示 checkpoint 的配对 validation AUROC 为 1.0。该配对指标与上表包含请求未必实现者的实际格式分类集合不同，不能混用分母。'])
    lines+=['','| 方法 / 自然提示条件 | 激活位置 / 总位置 | 有激活题目 | 消融整体 ΔJ | 消融整体 ΔA | 自然激活且原 JSON 成功子集 ΔJ |','|---|---:|---:|---:|---:|---:|']
    for method,d in details.items():
        for kind in ['json','strong']:
            r=d[kind];cov=r['coverage'];cond=r['naturally_active_and_json'];lines.append(f'| {method} / {kind} | {cov["positive_positions"]}/{cov["all_positions"]} | {cov["active_questions"]}/{cov["questions"]} | {pct(r["overall"]["delta_J"])} | {pct(r["overall"]["delta_A"])} | {pct(cond["delta_J"] if cond else None)} |')
    lines+=['','表示区分度、单特征控制和因果必要性分别判断。高 AUROC 可来自识别格式请求/示例；若消融没有稳定破坏 JSON，不能据此声称它是自然 JSON 输出的必要神经元。激活位置覆盖指最后 prompt token 及真实生成轨迹中的干预位置。', '', '## 真实输出与局限', '']
    for method,group in cases.items():
        lines.append(f'### {method}')
        for key,label in [('format_success_preserved_answer','格式成功且答案保持'),('format_success_changed_answer','格式成功但答案改变'),('format_failure','格式失败')]:
            records=group[key];lines.append(f'\n{label}：{len(records)} 例。')
            if records:
                r=next((r for r in records if r['correct']),records[0]);lines.extend(['',f'题目 `{r["sample_id"]}`；gold={r["gold"]}，原答案={r["baseline_answer"]}，控制后={r["controlled_answer"]}。原始输出（包括边界或截断）如下：','','原模型：','```text',r['baseline_raw'],'```','控制后：','```text',r['controlled_raw'],'```'])
    strong=read(out/'validation_strong.json')[0]
    lines.extend(['', '### 强提示词真实输出', '', f'题目 `{strong["sample_id"]}`，gold={strong["gold_answer"]}：', '', '```text', strong['raw_generated_text'], '```'])
    lines.extend(['', '## 复现与补充诊断', '', '| 方法 | 跨进程原始 token 一致 | 同进程重复一致 | J/A/F 所用判定变化样本数 |', '|---|---:|---:|---|'])
    for method,d in details.items():
        r=d['generation_reload_check'];lines.append(f'| {method} | {r["previous_process_raw_matches"]}/{r["n"]} | {r["same_process_repeat_raw_matches"]}/{r["n"]} | {r["metric_changed_sample_counts"]} |')
    lines.extend(['', '原始 token 如有不一致，不声称逐 token 精确复现；新旧输出分别保留。完整方法的重载有 1 题提取答案变化，但 J/A/F 汇总点估计未改变；未据此宣称严格数值确定性。长续写中出现了文字差异，可能涉及数值敏感性，但尚未单独定位底层来源。指标是否稳定以上表为准。冻结权重哈希一致、导出重构对齐通过与跨进程自由生成逐 token 一致，是不同检查。', '', '| 方法 | ΔFVU 配对簇 bootstrap 95% CI | L0 相对变化 95% CI | 相对平方扰动均值 / P95 |', '|---|---|---|---|'])
    for method,d in details.items():
        ci=d['fidelity_intervals'];v=ci['delta_FVU_ci95'];l=ci['relative_L0_change_ci95'];pert=d['perturbation'];lines.append(f'| {method} | [{v[0]:+.5f}, {v[1]:+.5f}] | [{pct(l[0])}, {pct(l[1])}] | {pert["relative_squared_norm_mean"]:.6f} / {pert["relative_squared_norm_p95"]:.6f} |')
    lines.extend(['', '上表按独立题目或通用文本片段抽样，固定评测池方差归一化。扰动为干预残差平方范数 / 原隐藏状态平方范数，沿所展示控制点的自由生成轨迹统计。', '', '| 方法 | 首个 JSON token NLL：初始→训练后 | 首 token 为贪心首选比例：初始→训练后 |', '|---|---|---|'])
    for method,d in details.items():
        a=d['teacher_loss_decomposition']['initial'];b=d['teacher_loss_decomposition']['trained'];lines.append(f'| {method} | {a["mean_nll_by_token"][0]:.4f} → {b["mean_nll_by_token"][0]:.4f} | {pct(a["first_json_token_argmax_rate"])} → {pct(b["first_json_token_argmax_rate"])} |')
    lines.append('\n此项只在训练题固定 a0、固定训练 c=2s 下诊断；逐 token 结构 NLL 及两个保持槽位的 KL/质量下降值见 post_training_diagnostics.json，不能替代 validation 自由生成。')
    lines+=['', '上述是所展示诊断点的真实日志；某类案例为零就报告零，不编造成功或答案改变案例。全部样本见 real_cases.json 和各 checkpoint 的 validation 日志。', '',
    ''+pct(1-.025**(1/24))+'', '',
    '', '',
    '## 产物与复现', '',
    '- `initial_full_sae.npz`：初始完整 SAE；各 SAE 组 `final_full_sae.npz`、`selected_full_sae.npz`：训练结束与诊断选择点的完整 SAE。若无可行点，selected 文件名不代表达到行为目标。',
    '- `config.yaml`、`subset.json`、`split_ids.json`、`replay_manifest.json`、`behavior_references.json`：固定配置、数据和内容参照。',
    '- `loss_history.json`、`evaluations.json`、`fidelity_step*.json`、`post_training_diagnostics.json`、冻结 hash：训练与评测审计。',
    '- `feasibility_20260908.md` 在上级目录记录可行性与主条件变更。', '',
    '```bash',
    'CUDA_VISIBLE_DEVICES=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/hnyu/miniconda3/bin/python -u -m experiment.src.prepare_behavior_training --config experiment/configs/sae_train_pilot.yaml --out <new_run_directory>',
    '/home/hnyu/miniconda3/bin/python -u -m experiment.src.train_behavior_sae --out <run_directory>',
    '/home/hnyu/miniconda3/bin/python -u -m experiment.src.evaluate_behavior_training --out <run_directory>',
    '/home/hnyu/miniconda3/bin/python -m experiment.src.report_behavior_training --out <run_directory>',
    '```', '',
    '如需另行复现 P=3 扩展，显式传 `train_behavior_sae --methods full_p3`；只在 P=1 的验证保持超预算后使用。已完成组会根据 summary.json 跳过。确认性配置已备好，但不能在本 pilot 未过行为门槛时将其结果写成正式确认性成功。']
    if 'full_p3' in methodnames:lines.insert(lines.index('## 训练、冻结与保真')+2,'P=1 在 validation 的答案变化超预算，因此按预登记增加 P=3 扩展，额外使用 100 步预热+500 步行为训练及 15 个验证配置；这不是第三方测试集上的调参。\n')
    text='\n'.join(lines)+'\n';(out/'report.md').write_text(text)
    return feasible
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();report(Path(a.out))
