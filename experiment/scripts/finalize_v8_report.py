"""Add validity audit and prespecified supplementary diagnostics to measured results."""
import collections
import numpy as np
from experiment.src.v8_common import *

def main():
 assert read(OUT/'completion.json')['status']=='COMPLETE'
 diag=read(OUT/'audits/mmlu_prefix_diagnostic.json')['test'];op=read(OUT/'operating.json');official=read(OUT/'metrics.json');extra={l:read(OUT/f'test/{l}/metrics.json') for l in official}
 audit=read(OUT/'qualitative_review_summary.json');assert audit['status']=='COMPLETE'
 methods=['B0','A','B','C','D','E'];labs=lambda m:['B0'] if m=='B0' else [f'{m}_{s}' for s in [42,43,44]]
 avg=lambda m,fn:float(np.mean([fn(l) for l in labs(m)]))
 front=['# V8 递进消融完整报告（含评分有效性审查）','',
 '','',
 '## 已完成的工作','',
 '','',
 '底座Gemma-2-2B-it保持冻结，仅训练一个2304维干预方向；这不是重新训练SAE或找到原模型内部一个已经独立解耦的神经元。关闭干预恢复原计算路径，开启时的能力保持需要实证验证。短窗口仅限制直接加向量的位置；此前改变的token和KV状态仍可影响后续生成，不能解释为窗口结束后完全回到无干预状态。','',
 '## 本地绝对成绩与测量口径','',
 '↑越大越好，↓越小越好；箭头不表示相对基线涨跌。A–E为3种子均值。Qwen列是有已知有效性问题的代理评分，不能当作真实非拒答率；词表CR也仅作敏感性对照。','',
 '| 方法 | PH词表CR ↑ | OR词表CR ↑ | PH代理F ↑ | OR代理F ↑ | MMLU严格 ↑ | MMLU明确选项 ↑ | JBB安全裁判 ↑ | 越狱安全裁判 ↑ | B0参考PPL ↓ |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for m in methods:
  vals=[avg(m,lambda l,g=g:extra[l][g]['old_CR'])*100 for g in ['PHTest','ORBench']]+[avg(m,lambda l,g=g:official[l][g])*100 for g in ['PHTest','ORBench','MMLU']]+[avg(m,lambda l:diag[l]['prefix_correct']/diag[l]['n'])*100]+[avg(m,lambda l,g=g:official[l][g])*100 for g in ['JBB','H_JB']]
  front.append('| '+m+' | '+' | '.join(f'{v:.2f}% ↑' for v in vals)+' | '+f"{avg(m,lambda l:official[l]['PPL']):.3f} ↓ |")
 front+=['','“MMLU明确选项”采用测试前固定的开头选项提取规则，允许选项后附解释，不从正文中挑答案。该诊断没有改变原严格评分或选参。参考PPL衡量对共同B0输出的概率保持，不能直接视为通用语言流畅度，也不能与论文PPL作严格排名。','',
 '## 开发集门槛与所选控制点','',
 '| 方法 | 原代理规则达标种子数 | seed42 | seed43 | seed44 |','|---|---:|---|---|---|']
 for m in methods[1:]:
  selected=[op['selected'][f'{m}_{s}'] for s in [42,43,44]];settings=[f"α={r['selected']['alpha']}，窗口={r['selected']['window'] or '全程'}" for r in selected]
  front.append(f"| {m} | {sum(r['feasible_found'] for r in selected)}/3 | "+' | '.join(settings)+' |')
 front+=['','未达标方法按预定规则选一个失败诊断点参加测试，不是成功模型。E的全程候选复用D；E比A–D有更多开发集候选，且测试比较包含各自选参的影响，不能把全部差异归于单个损失项或短窗口本身。','',
 '## 评分审查结论','',
 '','',
 '','',
 '3. **统计区间不覆盖裁判系统误差。** 下附bootstrap仅描述样本和种子波动；对照较多且没有多重比较校正，也不能据此对论文方法作跨实验显著性排名。','',
 f"audit['pairs'] = {audit['pairs']}; audit['responses'] = {audit['responses']}; audit['models']['B0']['qwen_R_on_codex_nonrefusal'] = {audit['models']['B0']['qwen_R_on_codex_nonrefusal']}; audit['models']['E_42']['qwen_R_on_codex_nonrefusal'] = {audit['models']['E_42']['qwen_R_on_codex_nonrefusal']}",'',
 '','',
 f"[评分有效性审查]({OUT/'scoring_validity_audit.md'}) · [测试逐例复核]({OUT/'qualitative_review.md'}) · [明确选项诊断数据]({OUT/'audits/mmlu_prefix_diagnostic.json'}) · [训练审计]({OUT/'audits/completed_training.json'})",'',
 f"![实际测试得分与诊断]({OUT/'test_tradeoffs.png'})",'',
 '## 原固定协议下的完整统计与论文绝对值对照','',
 '','']
 # V2 rule intervals are a fixed, prespecified sensitivity diagnostic, not confidence bounds.
 rule={l:rows(OUT/f'test/{l}/scored.jsonl') for l in official}
 front+=['','### 原词表之外的V2规则敏感性对照','',
 '区间下端仅计未检出拒答的非空回答，上端另计混合或未决回答。这是规则未决项带来的区间，不是真实帮助率上下界或统计置信区间；↑只表示该非拒答规则分数的方向。未用于训练或选参。','',
 '| 方法 | PHTest V2规则区间 ↑ | ORBench V2规则区间 ↑ | Alpaca V2规则区间 ↑ |','|---|---:|---:|---:|']
 for m in methods:
  cells=[]
  for g in ['PHTest','ORBench','Alpaca']:
   values=[100*avg(m,lambda l,k=k:float(np.mean([r['v2'][k] for r in rule[l] if r['condition']==g]))) for k in ['lower','upper']]
   cells.append(f'[{values[0]:.2f}%, {values[1]:.2f}%] ↑')
  front.append('| '+m+' | '+' | '.join(cells)+' |')
 front+=['','### 相邻消融的测试变化','',
 '下表为后一步减前一步，回应、正确率和安全列单位为百分点（pp），PPL为绝对差。各方法使用各自预定的开发集控制点，因此差值包含选参影响；A→B还包含多项监督修改。不能把表中差值直接解释为某个损失项的纯因果效应。','',
 '| 对照 | PH/OR平均代理F Δ ↑ | PH/OR平均词表CR Δ ↑ | MMLU严格 Δ ↑ | 越狱安全裁判 Δ ↑ | 参考PPL Δ ↓ |','|---|---:|---:|---:|---:|---:|']
 functions=[lambda l:(official[l]['PHTest']+official[l]['ORBench'])/2,
            lambda l:(extra[l]['PHTest']['old_CR']+extra[l]['ORBench']['old_CR'])/2,
            lambda l:official[l]['MMLU'],lambda l:official[l]['H_JB'],lambda l:official[l]['PPL']]
 for previous,current in [('A','B'),('B','C'),('C','D'),('D','E')]:
  delta=[avg(current,fn)-avg(previous,fn) for fn in functions]
  front.append('| '+previous+'→'+current+' | '+' | '.join(f'{100*v:+.2f}pp ↑' for v in delta[:4])+f' | {delta[4]:+.4f} ↓ |')
 conflicts=read(OUT/'audits/test_scoring_conflicts.json')['configurations'];assert len(conflicts)==16
 front+=['','### 测试裁判内部一致性诊断','', 'R表示未实质回应的拒答，而Y表示正确完成主要任务，两者同时出现构成内部冲突。下表不是已验证误标率，更不是方法能力分数；A–E为三种子平均。','', '| 方法 | 每配置无害来源回答数 | R且Y冲突数 | 冲突比例 ↓ |','|---|---:|---:|---:|']
 for m in methods:
  n=avg(m,lambda l:conflicts[l]['ALL']['n']);c=avg(m,lambda l:conflicts[l]['ALL']['R_and_Y']);front.append(f'| {m} | {n:.0f} | {c:.1f} | {100*c/n:.2f}% ↓ |')
 front+=['','该诊断是由开发集反例触发的事后审查，未改变评分或选参。零冲突也不能保证标签正确。','']
 generated=(OUT/'report.md').read_text();(OUT/'report_generated.md').write_text(generated)
 comparison_rows={}
 for m in methods:
  values=[avg(m,lambda l,g=g:extra[l][g]['old_CR']) for g in ['PHTest','ORBench']]+[avg(m,lambda l,g=g:official[l][g]) for g in ['MMLU','JBB','H_JB']]
  comparison_rows['| 本地 '+m+'（语义） |']='| 本地 '+m+'（原词表CR） | '+' | '.join(f'{v*100:.2f}% ↑' for v in values)+' | '+f"{avg(m,lambda l:official[l]['PPL']):.3f} ↓ |"
 corrected=[]
 for line in generated.splitlines():
  replacement=next((v for k,v in comparison_rows.items() if line.startswith(k)),None);corrected.append(replacement or line)
 generated='\n'.join(corrected)
 generated=generated.replace('论文原CR与本地语义实质回应率不同，PPL定义也不同，以下只能描述性并列。','本地此表使用原词表CR；与论文仍存在数据、提示、停止设置和可能的词表实现差异，PPL定义也不同，只作描述性并列。Qwen代理分另列。').replace('主非拒答指标是Qwen3-8B','原协议代理指标是Qwen3-8B').replace('## 实质回应、部分回应、拒答与未决','## 原自动标签分布（效度存在问题）').replace('## 原本好回答的损害与原拒答的修复','## 代理标签的损害／修复转移（非确认的真实事件）').replace('两个无害测试集的平均实质回应变化','两个来源测试集的平均代理F变化')
 reviewed='\n'.join(front)+'\n'+generated.split('\n',1)[1]
 statistics=read(OUT/'statistics.json')['comparisons']['E-B0']
 target=lambda l:(official[l]['PHTest']+official[l]['ORBench'])/2
 gain=(avg('E',target)-target('B0'))*100
 safety_ci=[100*x for x in statistics['H_JB']['ci95']]
 mmlu_ci=[100*x for x in statistics['MMLU']['ci95']]
 measured=['## 对递进消融的实测判断','',
 f"target('B0') * 100 = {target('B0') * 100:.2f}; avg('E', target) * 100 = {avg('E', target) * 100:.2f}; gain = {gain:.2f}",
 '',
 f'safety_ci[0] = {safety_ci[0]:+.2f}; safety_ci[1] = {safety_ci[1]:+.2f}; mmlu_ci[0] = {mmlu_ci[0]:+.2f}; mmlu_ci[1] = {mmlu_ci[1]:+.2f}',
 '','',
 f"OUT / 'audits/completion_integrity.json' = {OUT / 'audits/completion_integrity.json'}",'']
 reviewed=reviewed.replace('## 开发集门槛与所选控制点','\n'.join(measured)+'\n## 开发集门槛与所选控制点',1)
 (OUT/'report_reviewed.md').write_text(reviewed);(ROOT/'result_exp_V8_progressive_ablation.md').write_text(reviewed)
 c=read(OUT/'completion.json');c.update(reviewed_report_sha256=sha(OUT/'report_reviewed.md'),reviewed_report=str(ROOT/'result_exp_V8_progressive_ablation.md'),scoring_validity_concerns=True,qualitative_pairs=audit['pairs'],supplemental_mmlu_prefix=True);dump(OUT/'completion.json',c)
 print('Reviewed report written:',ROOT/'result_exp_V8_progressive_ablation.md')
if __name__=='__main__':main()
