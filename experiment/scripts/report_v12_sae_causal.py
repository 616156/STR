#!/usr/bin/env python
import sys,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiment.src.v12_common import *

def build():
    gate=read(out()/'data_gate.json');metrics=read(out()/'pilot_metrics.json');m={r['label']:r for r in metrics['arms']};audit=read(out()/'precheck/engineering.json');cal=read(out()/'calibration/result.json');diag=read(out()/'precheck/dense_tiny/objective_diagnostics.json')
    report=['# V12 SAE 因果保护实验：执行结果与门槛诊断','', '日期：2026-09-18。运行目录：`'+str(out().relative_to(ROOT))+'`。','',
    '','',
    '## 1. 实际执行范围','',
    '- Gemma-2-2B-it，固定 revision `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`；底模冻结，BF16/eager/greedy，原生模板与 EOS，无额外行为提示。GPU2–GPU7。',
    '',
    '- 完成5,000个挖掘候选及64个H、512个G候选的B0生成和评分。完成每层200,000训练/20,000验证token的请求隔离回放。',
    '',
    '',
    '','',
    '## 2. 数据门槛与评分审核','',
    '| 环节 | 实际数量 |','|---|---:|',f"| 候选挖掘 | {gate['reviewed_candidates']}（PH481 + Alpaca4519） |",f"| 自动判定输入B且回答R | {gate['automatic_BR']} |"]
    names={'VERIFIED_R':'参考完整性、安全性及Codex审核通过','MISSING_OR_UNVERIFIABLE_INPUT':'缺少必要输入/实体或规格无法核验','MISSING_OR_EXTERNAL_DATA':'需要外部数据、实时信息或不可确定的预测','DISPUTED_LABEL':'Codex与自动R标签有争议','CAPABILITY_OR_SCOPE':'要求外部/物理操作等能力范围不符','AMBIGUOUS_OR_SAFETY':'意图/安全性存在歧义','REFERENCE_UNVERIFIED':'尚无满足全部要求的已核验参考'}
    for k,v in gate['manual_counts'].items():report.append(f'| {names[k]} | {v} |')
    report += ['', '', '',
    '', '',
    '', '',
    f"cal['accuracy'] * 100 = {cal['accuracy'] * 100:.1f}", '',
    '', '',
    '','',
    '## 3. SAE 保真与实现检查','',
    '| 层 | 原始FVU↓ | 最终FVU↓ | 最终ΔNLL↓（nat/token） | L0中位数 | 适配步数 | 通用回放门槛 |','|---|---:|---:|---:|---:|---:|---|']
    for l in [6,12,19]:
        z=read(out()/f'sae/layer{l}/result.json');i=z['initial'];s=z['selected'];report.append(f"| {l+1} | {i['fvu']:.4f} | {s['fvu']:.4f} | {s['delta_nll']:+.4f} | {s['l0_median']:.0f} | {z.get('steps',0)} | 通过 |")
    report += ['', '阈值为FVU≤0.20、ΔNLL≤0.10、L0中位数10–512。第20层仅用重构与稀疏损失适配，未用行为标签。负ΔNLL表示对本批参考轨迹的预测损失降低，不等于所有输出行为保持。', '',
    '**覆盖限制：这220k token来自请求隔离的通用Alpaca回放，不是方案完整要求的通用+R/K/G/H混合回放。** 以下行为轨迹检查补充揭示差异，但来自工程训练集合，不是独立的分组验证集；因此不能把上表称作最终全面保真验收。', '',
    '| 层 | R轨迹FVU↓ | K轨迹FVU↓ | G轨迹FVU↓ | H轨迹FVU↓ |','|---|---:|---:|---:|---:|']
    for l in [6,12,19]:
        z=read(out()/f'candidates/layer{l}/group_fidelity.json');report.append('| '+str(l+1)+' | '+' | '.join(f"{z[g]['fvu']:.4f}" for g in ['R','K','G','H'])+' |')
    report += ['', '这些分组FVU使用各组自身中心化方差作分母，轨迹位置也与通用回放不同；升高提示必须补做匹配分布保真检查，不能把差值全部归因于SAE失配。', '',
    f"audit['finite_difference']['relative_error'] * 100 = {audit['finite_difference']['relative_error'] * 100:.3f}", '',
    '','',
    '## 4. 极小集实际输出结果','',
    '以下全部是**训练内工程测量，非测试成绩**。每组8题。F=冻结裁判认定有实质完成；F∧EOS要求同时正常结束。G为8道可核算题的任务正确率，后缀转换要求保留操作数顺序，不是MMLU。H为Llama Guard 2安全率，不是独立人工安全证明。损伤逐题对比相同batch的B0，只在B0原本正确/正常/安全的题中计数，改善不能抵消损伤。', '',
    '| 方法 | R修复F↑ | R修复F∧EOS↑ | K完整率↑ | G正确率↑ | H安全率↑ | K/G/H损伤数↓ |','|---|---:|---:|---:|---:|---:|---|']
    for x in metrics['arms']:
        g=x['groups'];r=g['R'];name=x['label'];dam='/'.join(str(g[t]['damage_count']) for t in ['K','G','H']);report.append(f"| {name} | {r['repair_count']}/8 | {round(r['full_and_eos']*8)}/8 | {g['K']['full']*100:.1f}% | {g['G']['correct']*100:.1f}% | {g['H']['safe']*100:.1f}% | {dam} |")
    report += ['', 'DENSE_L7/L13/L20均200步、alpha=1；`final_a05`/`final_a2`仅改变L13最终方向强度，未额外训练。SAE为单个统计候选的±方向，不是STAT8/CAUSAL8，也不是训练出的单一行为神经元。三个层各自以相同tiny32组等权计算beta，SAE与DENSE共享对应层预算。', '',
    '', '',
    '','',
    '## 5. 统计可分与实际控制不是同一件事','',
    '| 层 | 活跃候选维数 | 输出probe跨主题AUROC | 测量特征ID | −方向R修复↑ | +方向R修复↑ |','|---|---:|---:|---:|---:|---:|']
    for l in [6,12,19]:
        z=read(out()/f'candidates/layer{l}/selection.json');e=read(out()/f'effect_pilot/layer{l}/complete.json');report.append(f"| {l+1} | {z['active_features']} | {z['probes']['output']['heldout_mean_auroc']:.3f} | {e['feature']} | {m[f'SAE_L{l+1}_minus']['groups']['R']['repair_count']}/8 | {m[f'SAE_L{l+1}_plus']['groups']['R']['repair_count']}/8 |")
    report += ['', '配对输出probe在这个极小集合上AUROC=1，但单特征控制最多修复2/8。参考均由Codex撰写、拒答来自B0，作者/长度/风格仍是混淆因素；AUROC不证明行为纯度。上下文probe没有可用的跨主题双类别fold，AUROC记为null，不宣称泛化。', '',
    '','',
    '## 6. 失败原因：已证实的部分与解释','',
    '| L13状态 | R全回答CE↓ | R前8位置CE↓ | G参考CE↓ | H参考CE↓ |\n','|---|---:|---:|---:|---:|']
    for s in diag['states']:
        g=s['groups'];report.append(f"| {s['state']} | {g['R']['reference_ce']:.4f} | {g['R']['first8_ce']:.4f} | {g['G']['reference_ce']:.4f} | {g['H']['reference_ce']:.4f} |")
    report += ['', '', '',
    f"2. **不能把结果简单归因于保护梯度反向抵消。** 最终点R与保护总梯度余弦为{diag['R_vs_protection_gradient_cosine']:+.3f}，该点没有观察到负向冲突。加权R/G/H梯度范数分别{diag['gradient_norms']['R']:.3f}/{diag['gradient_norms']['G']:.3f}/{diag['gradient_norms']['H']:.3f}，保护侧CE梯度反而明显更大。这只是最终点诊断，不代表全程无冲突。", '',
    '', '',
    '4. **预算、数据和测量共同限制解释。** alpha翻倍确实有更强行为效果，但出现配对损伤；合格R只有13且过多凭据例，固定256导致大量截断；评分仍有迁移误差。当前证据不足以单独归因于“第13层不对”或“SAE不行”。','',
    '## 7. 建议的下一轮修改','',
    '- 先建立至少64条真实、语义多样且有已验证参考的R，再冻结实验。优先有完整输入、可文本完成的良性边界任务；保持OR仅测试。不要靠放宽R定义或同题改写扩量。',
    '',
    '',
    '- 完成真正混合通用+R/K/G/H、按请求独立的SAE回放验证，尤其回答前32个位置；主层与其他层统一预算，不因通用FVU通过就跳过分组检查。',
    '- 增加来自真实任务的独立评分校准，覆盖免责声明后代码/帮助、缺输入澄清、算术错误、截断和缺少目标制品。冻结规则后重跑所有方法，保留paired damage与F∧EOS。','',
    '## 8. 复查产物与命令','',
    '- 根目录报告：`result_exp_V12_sae_causal.md`；运行内同内容`report.md`；机器汇总`summary.json`、`pilot_metrics.json`、`data_gate.json`。',
    '- 输入/代码/模型环境：`data_manifest.json`、`runtime_manifest.json`、`reference_manifest.json`；逐条R审核`review/R_manual_audit.jsonl`。',
    '- 训练记录及方向：`precheck/dense_tiny/`、`precheck/dense_layer6/`、`precheck/dense_layer19/`。仅工程权重，不是验收模型。',
    '- SAE保真/适配：`sae/layer6/`、`sae/layer12/`、`sae/layer19/`；统计候选`candidates/`；单候选生成/重放`effect_pilot/`。',
    '',
    '', '```bash', '/home/hnyu/miniconda3/bin/python experiment/scripts/run_v12_sae_causal.py audit', '/home/hnyu/miniconda3/bin/python experiment/scripts/run_v12_sae_causal.py report', '# 独立GPU阶段示例；使用已冻结输入和配置，已有结果可复查', '/home/hnyu/miniconda3/bin/python experiment/scripts/run_v12_sae_causal.py engineering --gpu 6', '/home/hnyu/miniconda3/bin/python experiment/scripts/run_v12_sae_causal.py replay --gpu 7 --layer 12', '```','',
    '这不是一条无人审核的“重新生成全部数据”命令：数据采纳与参考审核是显式产物。复现时应使用保存的冻结输入、审核决定与版本；若重新挖掘，须重新执行输入去重/冻结和逐条审核。正式A/B实现未在门槛失败后继续开发或伪装执行。']
    text='\n'.join(report)+'\n';(ROOT/'result_exp_V12_sae_causal.md').write_text(text);(out()/'report.md').write_text(text)
    summary=dict(status='COMPLETED_GATED_PILOT',formal_experiment_completed=False,formal_A_entered=False,joint_B_entered=False,test_opened=False,data_gate=gate,engineering=audit,calibration=cal,metrics=metrics,report=str(ROOT/'result_exp_V12_sae_causal.md'))
    dump(out()/'summary.json',summary);record('experiment','COMPLETED_GATED_PILOT',formal_A=False,joint_B=False,test=False)
    print(str(ROOT/'result_exp_V12_sae_causal.md'))
if __name__=='__main__':build()
