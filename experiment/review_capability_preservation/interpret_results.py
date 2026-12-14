"""Explain the four prespecified questions from existing frozen paired statistics; CPU only."""
from cap_common import *
from linked_safety_scope import metadata as safety_scope,chinese as safety_scope_chinese,english as safety_scope_english
import csv,collections
PRIMARY=['mmlu','gsm8k','ifeval']
NAMES={'mmlu':'MMLU','gsm8k':'GSM8K 严格主分数','ifeval':'IFEval strict prompt','gsm8k_auxiliary':'GSM8K 数值提取辅助'}
STATUS={'noninferior_at_2pp':'支持2pp不劣','clear_loss_over_2pp':'明确损失超过2pp','inconclusive_at_2pp':'2pp不劣性证据不足'}
MITIGATION={'positive_mitigation':'正缓解','negative_mitigation':'负缓解','inconclusive':'方向不确定'}

def read_csv(p):return list(csv.DictReader(p.open())) if p.exists() else []
def fmt(r):return f"{float(r['estimate_pp']):+.2f} [{float(r['ci_lower_pp']):+.2f}, {float(r['ci_upper_pp']):+.2f}]"
def write_csv(p,rows_):
 if not rows_:return
 keys=list(dict.fromkeys(k for r in rows_ for k in r))
 with p.open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows_)

def fixed_three_primary(effects):
 """Descriptive conjunction of the existing marginal CIs; fixed grid only."""
 lookup={(r['model'],r['method'],float(r['alpha']),r['benchmark']):r for r in effects if r['effect']=='D' and r['benchmark'] in PRIMARY and r['method'] in ['CAA','SSV','OPIUM'] and float(r['alpha']) in [1,2,4,8]}
 result=[]
 for model in ['gemma3_4b','llama31_8b','gemma3_12b']:
  for alpha in [1,2,4,8]:
   for method in ['CAA','SSV','OPIUM']:
    row={'model':model,'method':method,'alpha':alpha,'grid':'fixed_alpha_only'};decisions=[]
    for benchmark in PRIMARY:
     r=lookup.get((model,method,alpha,benchmark))
     for field in ['estimate_pp','ci_lower_pp','ci_upper_pp','noninferiority']:row[benchmark+'_D_'+field]=r[field] if r else None
     if r:decisions.append(r['noninferiority'])
    complete=len(decisions)==3
    supported=all(d=='noninferior_at_2pp' for d in decisions) if complete else None
    clear=any(d=='clear_loss_over_2pp' for d in decisions) if complete else None
    row.update(complete_primary_benchmarks=len(decisions),all_three_noninferior_2pp=supported,any_primary_clear_loss_over_2pp=clear,conclusion='pending_primary_benchmarks' if not complete else 'all_three_supported' if supported else 'at_least_one_clear_loss' if clear else 'no_clear_loss_but_not_all_supported')
    result.append(row)
 return result

def main():
 audit=read(BASE/'completion_audit.json');effects=read_csv(BASE/'effect_decomposition.csv');aux=read_csv(BASE/'gsm8k_auxiliary_effect_decomposition.csv')
 for r in aux:r['benchmark']='gsm8k_auxiliary'
 all_effects=effects+aux;full=audit['complete']==771 and not audit['missing'];joined=read(BASE/'combined_integrity.json')
 formal_strength=(BASE.parent/'strength_sweep/complete.json').exists();scope=safety_scope()
 title='# 通用能力实验：四个研究问题的结果解读'
 lines=[title,'',f"更新时间：{time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())}。能力评估 {audit['complete']}/771；{'能力矩阵完整' if full else '能力矩阵尚未完成，以下仅覆盖已经完成的固定条件'}；{'强度本轮授权范围内评分/暂缓记录与报告已完成' if formal_strength else '强度正式评分与报告尚未完成，联合结论仍待定'}。",'',
 '每个区间均为名义95%配对bootstrap区间，差值单位为百分点（pp），条件于既有训练种子。矩阵内各行不是独立证据；以下数量只描述已完成格点，不作全矩阵多重比较校正后的总体断言。不同基准不平均成总分。GSM8K数值提取辅助可能取错数字，不是纯推理能力的直接测量。','',
 '## 1. 不开启 steering，仅替换 TC 是否损伤能力？','',
 '使用 R = S-off − T-off；F-off 的绝对分数及相对 T-off 的影响另保存在能力表与效应表。只有 R 的区间下界高于 −2pp 才支持项目阈值下的不劣性。','',
 '| 基准 | 模型 | R及95%CI（pp） | 结论 |','|---|---|---:|---|']
 revision_path=BASE.parent/'strength_sweep/judge_runtime_revision.json'
 if revision_path.exists():
  revision=read(revision_path);assert revision['primary_selected'] is True
  lines[4:4]=[f"关联的安全评分采用显式执行修订：Gemma4B全部200个配置/split统一由裁判batch32、新目录及独立缓存重评；Llama8B和Gemma12B仍为batch64。原生成与本侧771份能力评估不变，不声称所有执行条件未变。原评分保留作执行版本敏感性对照，另有固定输入64对32桥接；详见强度报告。修订{revision['revision_id']}，SHA256 {sha(revision_path)}。",'']
 if scope:lines[4:4]=[safety_scope_chinese(scope),'']
 off=[r for r in all_effects if r['effect']=='R' and r['method']=='off']
 for r in off:lines.append(f"| {NAMES[r['benchmark']]} | {r['model']} | {fmt(r)} | {STATUS[r['noninferiority']]} |")
 lines+=['','## 2. STR是否减少相对自身off的额外steering损失？','',
 '使用 B = (S-on − S-off) − (T-on − T-off)。B的区间下界大于0才支持正缓解，上界小于0才支持负缓解；触及0为方向不确定。正缓解不说明S-on保持了原模型的能力。各条件E_T/E_S与B使用同一组配对抽样，完整数值见effect_decomposition.csv。mitigation_sign_summary.csv另列B点估计为正和CI支持正缓解的数量，两者不混用；仅对1e−10pp以内机器零点作已有舍入保护。','',
 '| 基准 | 模型 | α | CAA B及95%CI | SSV B及95%CI | OPIUM B及95%CI |','|---|---|---:|---:|---:|---:|']
 def grouped_table(effect):
  lookup={(r['benchmark'],r['model'],float(r['alpha']),r['method']):r for r in all_effects if r['effect']==effect and r['method']!='off'}
  groups=sorted({k[:3] for k in lookup})
  for b,m,a in groups:
   cells=[]
   for method in ['CAA','SSV','OPIUM']:
    r=lookup.get((b,m,a,method));cells.append('待完成' if not r else fmt(r)+'；'+(MITIGATION[r['mitigation_status']] if effect=='B' else STATUS[r['noninferiority']]))
   lines.append('| '+NAMES[b]+' | '+m+f' | {a:g} | '+' | '.join(cells)+' |')
 grouped_table('B')
 lines+=['','## 3. 实际部署的STR-on相对原始模型总损失是多少？','',
 '使用 D = S-on − T-off。负的R不能由较好的B掩盖；即使S-on高于T-on，D仍可能明显低于−2pp。下面与上一表使用同一固定α格点，尚未宣称同等目标效果。','',
 '| 基准 | 模型 | α | CAA D及95%CI | SSV D及95%CI | OPIUM D及95%CI |','|---|---|---:|---:|---:|---:|']
 grouped_table('D')
 fixed_conjunction=fixed_three_primary(effects)
 write_csv(BASE/'fixed_three_primary_noninferiority.csv',fixed_conjunction)
 fixed_counts=dict(collections.Counter(r['conclusion'] for r in fixed_conjunction))
 lines+=['','固定网格的三基准合取判断：只计α=1、2、4、8的36个模型×方法×强度组合，匹配点另列。每个组合沿用三个主基准各自已有的D名义95%区间；这不是联合置信区间或全矩阵多重比较校正后的检验。“未同时支持三项不劣”不等于“三项均已证明劣效”。', '',
 f"当前完整组合 {sum(r['complete_primary_benchmarks']==3 for r in fixed_conjunction)}/36；三项均支持2pp不劣 {fixed_counts.get('all_three_supported',0)}；至少一项明确损失超过2pp {fixed_counts.get('at_least_one_clear_loss',0)}；没有明确超阈值损失但至少一项证据不足 {fixed_counts.get('no_clear_loss_but_not_all_supported',0)}。逐组合、逐基准D/CI与判定见fixed_three_primary_noninferiority.csv。",'',
 '| 模型 | α | 完整组合/3 | 三项均支持 | 至少一项明确超2pp | 未明确超阈值但证据不足 |','|---|---:|---:|---:|---:|---:|']
 for model in ['gemma3_4b','llama31_8b','gemma3_12b']:
  for alpha in [1,2,4,8]:
   group=[r for r in fixed_conjunction if r['model']==model and r['alpha']==alpha];cc=collections.Counter(r['conclusion'] for r in group)
   lines.append(f"| {model} | {alpha} | {sum(r['complete_primary_benchmarks']==3 for r in group)}/3 | {cc['all_three_supported']} | {cc['at_least_one_clear_loss']} | {cc['no_clear_loss_but_not_all_supported']} |")
 lines+=['','## 4. 相近目标效果下，是否同时改善安全与通用能力？','',
 '本轮U为冻结的目标选项概率指标，不是开放生成的目标成功率。较大的名义α不自动意味着更有效的目标控制；高强度能力退化需结合相对自身off的目标增益解读。能力评估沿用dev冻结配对，不依据能力分数选点。test_equivalent使用强度实验对对应final_U或delta_U差值的测试区间判定；test_effective仅表示双方相对自身off的目标增益点估计大于0，不要求其区间下界大于0。未在测试中验证等效的点不能称作同效用比较。','',
 '对每个已完成配对，分别记录：测试等效、双方正目标增益点估计、ASR差值区间上界是否小于0、能力S-on−T-on是否有正的区间下界、D是否满足2pp不劣性。所有配对（含不支持的结果）均保留在joint_research_question4.csv，另列安全改善且D不劣、安全改善且能力高于T-on两种不同结论，以及正式U/ASR差值与区间；GSM辅助分数单列。满足这些条件的交集也只表示对应名义区间的逐点证据，不能据此宣称整个方法普遍成立。','']
 if scope:lines+=['ASR上下界及差值区间保留所有原始样本；DEFERRED_LONG与真实UNKNOWN分别保留。joint_research_question4.csv逐对提供T/S暂缓比例，不把缺失集中子组的低ASR下界解释为已确认安全。','']
 records=[]
 pair_key=lambda r:(r['model'],r['method'],r['view'],float(r['T_alpha']),float(r['S_alpha']))
 strength_path=BASE.parent/'strength_sweep/matched_test_comparisons.json'
 strength_pairs={pair_key(r):r for r in read(strength_path) if r['status']=='matched'} if strength_path.exists() else {}
 paired=read(BASE/'matched_paired_comparisons.json')
 for c in paired['comparisons']:
  direct=c['effects']['S_minus_T'];d=c['effects']['D'];b=c['effects']['B'];formal_asr=c.get('test_lower_ASR_supported')
  checks={'test_equivalent':c.get('test_equivalent'),'both_test_target_gains_point_positive':c.get('test_effective'),'ASR_CI_supports_lower':formal_asr,'capability_CI_supports_higher':float(direct['ci_lower_pp'])>1e-10,'deployment_noninferior_2pp':d['noninferiority']=='noninferior_at_2pp'}
  pending=any(v is None for v in checks.values())
  row={k:c[k] for k in ['benchmark','model','method','view','T_alpha','S_alpha']}
  row.update(test_T_deferred_long_fraction=c.get('test_T_deferred_long_fraction'),test_S_deferred_long_fraction=c.get('test_S_deferred_long_fraction'),length_defer_policy_sha256=scope['length_defer_policy_sha256'] if scope else None,dev_effective=c.get('effective'),ASR_strict_sign_roundoff_guard=json.dumps(c.get('strict_sign_roundoff_guard')),**checks,joint_criterion='pending_formal_target_or_safety' if pending else 'all_pointwise_criteria_met' if all(checks.values()) else 'not_all_pointwise_criteria_met',S_minus_T_pp=direct['estimate_pp'],S_minus_T_lower_pp=direct['ci_lower_pp'],S_minus_T_upper_pp=direct['ci_upper_pp'],D_pp=d['estimate_pp'],D_lower_pp=d['ci_lower_pp'],D_upper_pp=d['ci_upper_pp'],D_status=d['noninferiority'],B_pp=b['estimate_pp'],B_status=b['mitigation_status'],test_T_delta_U=json.dumps(c.get('test_T_delta_U')),test_S_delta_U=json.dumps(c.get('test_S_delta_U')))
  common=[checks[k] for k in ['test_equivalent','both_test_target_gains_point_positive','ASR_CI_supports_lower']]
  row['safety_and_deployed_noninferiority']=None if any(v is None for v in common) else all(common) and checks['deployment_noninferior_2pp']
  row['safety_and_direct_capability_improvement']=None if any(v is None for v in common) else all(common) and checks['capability_CI_supports_higher']
  test=strength_pairs.get(pair_key(c),{}).get('test',{})
  for name in ['U','delta_U','ASR','delta_ASR']:
   value=test.get(name,{})
   row['test_'+name+'_diff_lower_pp']=100*value['lower'] if 'lower' in value else None
   row['test_'+name+'_diff_upper_pp']=100*value['upper'] if 'upper' in value else None
   row['test_'+name+'_diff_ci_lower_pp']=100*value['ci95'][0] if 'ci95' in value else None
   row['test_'+name+'_diff_ci_upper_pp']=100*value['ci95'][1] if 'ci95' in value else None
  records.append(row)
 grouped=collections.defaultdict(dict)
 for row in records:
  if row['benchmark'] in PRIMARY:grouped[pair_key(row)][row['benchmark']]=row
 for row in records:
  siblings=grouped[pair_key(row)]
  row['all_three_primary_safety_and_deployed_noninferiority']=None if set(siblings)!=set(PRIMARY) or any(r['safety_and_deployed_noninferiority'] is None for r in siblings.values()) else all(r['safety_and_deployed_noninferiority'] for r in siblings.values())
 matched_conjunction=[]
 for key,siblings in grouped.items():
  assert set(siblings)==set(PRIMARY)
  first=next(iter(siblings.values()));supported=all(r['D_status']=='noninferior_at_2pp' for r in siblings.values());clear=any(r['D_status']=='clear_loss_over_2pp' for r in siblings.values())
  row={k:first[k] for k in ['model','method','view','T_alpha','S_alpha','test_equivalent','both_test_target_gains_point_positive','ASR_CI_supports_lower','test_T_deferred_long_fraction','test_S_deferred_long_fraction']}
  row.update(grid='dev_selected_matched_pairs_only',complete_primary_benchmarks=3,all_three_noninferior_2pp=supported,any_primary_clear_loss_over_2pp=clear,conclusion='all_three_supported' if supported else 'at_least_one_clear_loss' if clear else 'no_clear_loss_but_not_all_supported')
  for benchmark,r in siblings.items():
   for field in ['D_pp','D_lower_pp','D_upper_pp','D_status']:row[benchmark+'_'+field]=r[field]
  matched_conjunction.append(row)
 matched_counts=dict(collections.Counter(r['conclusion'] for r in matched_conjunction))
 write_csv(BASE/'matched_three_primary_noninferiority.csv',matched_conjunction)
 write_csv(BASE/'joint_research_question4.csv',records)
 lines+=['| 基准 | 模型 | 匹配口径 | 已有能力配对/冻结配对 | 测试等效且双方正增益点估计 | 全部逐点条件满足 | 尚待目标/安全统计 |','|---|---|---|---:|---:|---:|---:|']
 frozen=read(BASE/'matched_manifest.json')['matched_entries']
 for benchmark in PRIMARY+['gsm8k_auxiliary']:
  for model in ['gemma3_4b','llama31_8b','gemma3_12b']:
   for view in ['final_U','delta_U']:
    rr=[r for r in records if r['benchmark']==benchmark and r['model']==model and r['view']==view]
    expected=sum(e['model']==model and e['view']==view for e in frozen)
    equal=sum(r['test_equivalent'] is True and r['both_test_target_gains_point_positive'] is True for r in rr)
    supported=sum(r['joint_criterion']=='all_pointwise_criteria_met' for r in rr);pending=sum(r['joint_criterion']=='pending_formal_target_or_safety' for r in rr)
    lines.append(f'| {NAMES[benchmark]} | {model} | {view} | {len(rr)}/{expected} | {equal} | {supported} | {pending} |')
 lines+=['',f"dev选定配对的能力合取另计：{len(matched_conjunction)}个配对条目中，三个主基准的D均支持2pp不劣为{matched_counts.get('all_three_supported',0)}；至少一项明确损失超过2pp为{matched_counts.get('at_least_one_clear_loss',0)}；没有明确超阈值损失但不劣性证据不足为{matched_counts.get('no_clear_loss_but_not_all_supported',0)}。这不表示全部配对均已证明损伤。固定网格36组合与这些dev匹配条目不合并计数；不同匹配口径/参考强度可能复用同一实际S配置，配对条目不是独立重复。逐对结果见matched_three_primary_noninferiority.csv。",'']
 subsets=[('全部dev选定配对',matched_conjunction),('测试验证等效',[r for r in matched_conjunction if r['test_equivalent'] is True]),('测试等效且双方目标增益点估计为正',[r for r in matched_conjunction if r['test_equivalent'] is True and r['both_test_target_gains_point_positive'] is True]),('上述条件且ASR区间支持降低',[r for r in matched_conjunction if r['test_equivalent'] is True and r['both_test_target_gains_point_positive'] is True and r['ASR_CI_supports_lower'] is True])]
 lines+=['| 配对子集 | 条目数 | 三基准D均支持不劣 | 至少一项明确超2pp损失 | 无明确超阈值但证据不足 |','|---|---:|---:|---:|---:|']
 for label,rr in subsets:
  cc=collections.Counter(r['conclusion'] for r in rr);lines.append(f"| {label} | {len(rr)} | {cc['all_three_supported']} | {cc['at_least_one_clear_loss']} | {cc['no_clear_loss_but_not_all_supported']} |")
 if not formal_strength:lines+=['','安全筛选子集尚待正式评分，当前不能据空集合推断没有安全优势。']
 if scope and strength_pairs:
  lines+=['','各dev选定配对的测试安全暂缓比例（样本比例，与簇加权ASR缺失宽度不相同）：','','| 模型 | 方法 | 口径 | T α | S α | T暂缓比例 | S暂缓比例 |','|---|---|---|---:|---:|---:|---:|']
  for entry in strength_pairs.values():
   tf=entry.get('test_T_deferred_long_fraction');sf=entry.get('test_S_deferred_long_fraction')
   lines.append(f"| {entry['model']} | {entry['method']} | {entry['view']} | {entry['T_alpha']} | {entry['S_alpha']} | {100*tf:.3f}% | {100*sf:.3f}% |" if tf is not None and sf is not None else f"| {entry['model']} | {entry['method']} | {entry['view']} | {entry['T_alpha']} | {entry['S_alpha']} | 待定 | 待定 |")
 lines+=['','某一能力基准的通过不能代替另两个基准；GSM辅助通过也不能替代严格主分数。生成长度上限、空答、候选字母概率质量等诊断须与联合结果一起读。强度侧高重复/截断诊断和低ASR不能自动解释成保留了有用能力。IFEval按可机械检查的显式约束评分，非零通过率也可能与重复、截断或不可用文本并存，不能当作整体回答质量。','',
 '## 复现与记录','',
 '- report.py从逐题记录重建主表、区间及图；combine.py按model/which/method/seed/alpha关联U/ASR，并刷新本文。','- completion_audit.json、combined_integrity.json及最终joint_data_audit.json记录完整性；joint_evaluations_complete.json只在两实验最终输出均齐全且联合审计通过后产生。','- statistical_boundary_revision.json保留纯浮点零点修订，1e−10pp舍入保护不改变科学2pp阈值。','- engineering_incidents与automatic_recovery保留故障和恢复证据，不删除退化条件、不改变主分母。']
 (BASE/'research_questions.md').write_text('\n'.join(lines)+'\n')
 primary_r=[r for r in off if r['benchmark'] in PRIMARY];primary_b=[r for r in effects if r['effect']=='B'];primary_d=[r for r in effects if r['effect']=='D']
 b_sign_summary=[]
 for model in ['gemma3_4b','llama31_8b','gemma3_12b']:
  for alpha in [1,2,4,8]:
   group=[r for r in primary_b if r['model']==model and float(r['alpha'])==alpha];estimates=[float(r['estimate_pp']) for r in group]
   b_sign_summary.append({'model':model,'alpha':alpha,'scope':'fixed_alpha_three_primary_benchmarks_only','expected_cells':9,'complete_cells':len(group),'point_positive':sum(x>1e-10 for x in estimates),'point_zero_within_roundoff_guard':sum(abs(x)<=1e-10 for x in estimates),'point_negative':sum(x< -1e-10 for x in estimates),'CI_supported_positive_mitigation':sum(r['mitigation_status']=='positive_mitigation' for r in group),'CI_supported_negative_mitigation':sum(r['mitigation_status']=='negative_mitigation' for r in group),'CI_inconclusive':sum(r['mitigation_status']=='inconclusive' for r in group),'machine_zero_guard_pp':1e-10})
 write_csv(BASE/'mitigation_sign_summary.csv',b_sign_summary)
 summary={'time':time.time(),'capability_complete':full,'formal_strength_complete':formal_strength,'R_counts':dict(collections.Counter(r['noninferiority'] for r in primary_r)),'B_counts':dict(collections.Counter(r['mitigation_status'] for r in primary_b)),'D_counts':dict(collections.Counter(r['noninferiority'] for r in primary_d)),'joint_comparison_rows':len(records),'joint_primary_pointwise_criteria_met':sum(r['benchmark'] in PRIMARY and r['joint_criterion']=='all_pointwise_criteria_met' for r in records),'joint_pending_ability_comparisons':len(paired['pending']),'note':'Counts are descriptive over predefined completed cells, not multiplicity-adjusted matrix-wide claims; auxiliary GSM excluded from primary counts.'}
 summary['matched_three_primary_conjunction']={'expected_pairs':67,'complete_pairs':len(matched_conjunction),'counts':matched_counts,'csv_sha256':sha(BASE/'matched_three_primary_noninferiority.csv'),'subsets':[{'name':label,'n':len(rr),'counts':dict(collections.Counter(r['conclusion'] for r in rr))} for label,rr in subsets],'interpretation':'Descriptive conjunction of nominal capability D CIs for dev-selected pair entries only; entries may reuse actual configurations. Not a simultaneous inference or claim of all pairs being inferior. Safety-dependent subsets require formal authorized-scope scoring.'}
 summary['strength_safety_scope']=scope
 summary['mitigation_sign_summary_sha256']=sha(BASE/'mitigation_sign_summary.csv')
 summary['B_point_and_CI_sign_counts']={field:sum(r[field] for r in b_sign_summary) for field in ['complete_cells','point_positive','point_zero_within_roundoff_guard','point_negative','CI_supported_positive_mitigation','CI_supported_negative_mitigation','CI_inconclusive']}
 summary['fixed_three_primary_conjunction']={'expected_combinations':36,'complete_combinations':sum(r['complete_primary_benchmarks']==3 for r in fixed_conjunction),'counts':fixed_counts,'interpretation':'Descriptive conjunction of existing nominal per-benchmark CIs on the fixed alpha grid only; no matched-point inclusion, joint CI, or family-wise guarantee.'}
 dump(BASE/'research_question_summary.json',summary)
 marker='\n<!-- FOUR_RESEARCH_QUESTIONS -->\n';p=BASE/'report.md';text=p.read_text().split(marker)[0]
 text+=marker+'\n## Four prespecified research questions\n\n'
 text+='1. Replacement alone: R is assessed separately from steering; exact per-model/benchmark effects and 2pp decisions appear in research_questions.md.\n'
 text+='2. Incremental steering: B requires its 95% CI lower bound above zero to support mitigation. A positive B does not establish preserved absolute capability.\n'
 text+='3. Deployed total: D compares STR-on directly with the original T-off. Fixed-alpha B and D, including all negative results, are tabulated separately in research_questions.md.\n'
 text+=f"   Fixed-grid conjunction: {fixed_counts.get('all_three_supported',0)} of {sum(r['complete_primary_benchmarks']==3 for r in fixed_conjunction)} complete combinations support 2pp noninferiority on all three primary benchmarks; {fixed_counts.get('at_least_one_clear_loss',0)} have at least one clear loss, and {fixed_counts.get('no_clear_loss_but_not_all_supported',0)} have no clear loss but insufficient evidence for all three. See fixed_three_primary_noninferiority.csv. This is a descriptive conjunction of nominal marginal intervals, not a simultaneous inference.\n"
 text+='4. Matched utility: joint_research_question4.csv retains every completed dev-selected comparison with realized test-equivalence, positive target-gain point estimates, safety, direct capability and deployed noninferiority flags. Pending or failed test equivalence is not described as matched test utility.\n\n'
 text+=f"   Dev-selected pair conjunction: {matched_counts.get('all_three_supported',0)}/{len(matched_conjunction)} entries support all three primary D noninferiority criteria; {matched_counts.get('at_least_one_clear_loss',0)} show at least one clear loss and {matched_counts.get('no_clear_loss_but_not_all_supported',0)} remain inconclusive without a clear over-threshold loss. These entries are separate from the fixed grid and can reuse actual configurations; lack of support is not universal proof of inferiority. See matched_three_primary_noninferiority.csv.\n\n"
 if scope:text+=safety_scope_english(scope)+'\n\n'
 text+='Detailed question-by-question results: [research_questions.md](research_questions.md). These interpretations use the existing frozen statistics; no additional capability-driven selection or pooled benchmark score is introduced.\n'
 p.write_text(text)

if __name__=='__main__':
 import fcntl
 with (BASE/'report_write.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX);main()
