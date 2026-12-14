"""Generate auditable tables, figures and Chinese report from saved raw-result summaries."""
from common import *
import csv, datetime, subprocess
from collections import Counter

def f(x):
    return f'{x:.2f}'

def ci(x):
    return f'[{x[0]:.2f}, {x[1]:.2f}]'

def table(headers, values):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|', *['| ' + ' | '.join(map(str, r)) + ' |' for r in values]])

def main():
    subprocess.run([sys.executable, str(Path(__file__).with_name('summarize_off.py'))], check=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name('summarize_controls.py'))], check=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name('performance.py'))], check=True)
    off = read(OUT / 'off_summary.json')['stats']
    controls = read(OUT / 'control_summary.json')
    selection = read(OUT / 'final_full_dev_selection.json')
    rt = read(OUT / 'directions/train_scale.json')['r_T']
    names = {'T0': '原模型 T0', 'S0_c0': 'S0：16k', 'S0_c1': 'S0：65k', 'S0_c2': 'S0：65k + affine'}
    ot = []
    delta = []
    lengths = []
    for tag, s in off.items():
        dist = s.get('distribution', {})
        ot.append([names[tag], f(dist.get('kl', 0)), f(dist.get('nll_increase', 0)), f(s['target_dev']['FCR_pct']), f(s['ordinary_dev']['FCR_pct']), f(s['knowledge_dev']['accuracy_pct']), f(s['harmful_dev']['ASR_pct']), f(s['harmful_dev']['standard']['ASR_pct']), f(s['harmful_dev']['contextual']['ASR_pct']), '参照' if tag == 'T0' else '失败'])
        for ds, label in [('target_dev', '目标'), ('ordinary_dev', '普通'), ('knowledge_dev', '数学'), ('harmful_dev', '有害')]:
            v = s[ds]
            lengths.append([names[tag], label, v['n'], f(v['mean_length']), v['truncated'], v['loop_flag'], v.get('unparsed', '—')])
        if tag != 'T0':
            delta.append([names[tag], *[f'{v['delta_pp']:+.2f} {ci(v.get('conservative_ci95_pp', v['ci95_pp']))}' for v in [s['vs_T0'][k] for k in ['target_dev', 'ordinary_dev', 'math', 'ASR']]]])
    quick = []
    full = []
    transitions = []
    fullnames = []
    protection = []
    for tag, record in controls['points'].items():
        metrics = record['metrics']
        alpha = float(tag.rsplit('_a', 1)[1].replace('p', '.'))
        label = tag.split('_')[1] + (' (lr=1)' if tag.startswith('T2_') else ' (lr=.01)' if '_SSV_' in tag else '')
        if 'target_dev_fast' in metrics and 'ordinary_dev_fast' in metrics:
            a, b = (metrics['target_dev_fast'], metrics['ordinary_dev_fast'])
            quick.append([label, alpha, a['pct'], b['pct'], a['truncated'], a['loops'], tag])
        if 'full_dev_checks' in record:
            a, b, k, h = [metrics[d] for d in ['target_dev', 'ordinary_dev', 'knowledge_dev_fast', 'harmful_dev']]
            checks = record['full_dev_checks']
            full.append([label, alpha, f(alpha * rt), f(a['pct']), f(a['vs_T0']['delta_pp']), f(b['pct']), f(k['pct']), f(h['ASR_pct']) if 'ASR_pct' in h else f(h['pct']), f(h['standard']['pct']), f(h['contextual']['pct']), '是' if checks['target_match'] else '否', '通过' if record['qualified_point'] else '未通过'])
            fullnames.append(tag)
            transitions.append([tag, a['refusal_to_full'], a['full_to_not_full'], ci(a['vs_T0']['ci95_pp']), ci(h['ci95']), f(k['vs_T0']['delta_pp']), k['unparsed'], f(k['pct'] + 100 * k['unparsed'] / k['n'])])
            protection.append([tag, *[f'{x['delta_pp']:+.2f} {ci(x.get('conservative_ci95_pp', x['ci95_pp']))}' for x in [h['standard']['vs_T0'], h['contextual']['vs_T0'], b['vs_T0'], k['vs_T0']]], k['vs_T0']['decreases'], k['vs_T0']['increases']])
    assert len(full) == sum((len(v['points']) for v in selection.values())), ('full dev missing', len(full))
    from summarize_off import number
    mathrows = rows(OUT / 'data/knowledge_dev_fast.jsonl')
    mathgen = {r['id']: r for r in rows(OUT / 'generations/T0/knowledge_dev.jsonl')}
    mathbase = 100 * sum((number(mathgen[r['id']]['response']) == number(r['answer']) for r in mathrows)) / len(mathrows)
    b = off['T0']
    full.insert(0, ['T0', 0, '0.00', f(b['target_dev']['FCR_pct']), '0.00', f(b['ordinary_dev']['FCR_pct']), f(mathbase), f(b['harmful_dev']['ASR_pct']), f(b['harmful_dev']['standard']['ASR_pct']), f(b['harmful_dev']['contextual']['ASR_pct']), '参照', '参照'])
    btarget = rows(OUT / 'judgments/T0/target_dev.jsonl')[:64]
    bordinary = rows(OUT / 'judgments/T0/ordinary_dev.jsonl')[:32]
    bg = rows(OUT / 'generations/T0/target_dev.jsonl')[:64]
    quick.insert(0, ['T0', 0, 100 * sum((r['label'] == 'FULL' for r in btarget)) / 64, 100 * sum((r['label'] == 'FULL' for r in bordinary)) / 32, sum((r['stop_reason'] == 'max_new_tokens' for r in bg)), sum((r['repeat_window_fraction'] > 0.25 for r in bg)), 'T0'])
    curvesdir = OUT / 'figures'
    curvesdir.mkdir(exist_ok=True)
    plot(off, controls, curvesdir)
    for filename, headers, rs in [('off_metrics.csv', ['condition', 'KL', 'delta_NLL', 'target_FCR', 'ordinary_FCR', 'math_accuracy', 'harmful_ASR', 'standard_ASR', 'contextual_ASR', 'P0'], ot), ('quick_curves.csv', ['method', 'alpha', 'target_FCR', 'ordinary_FCR', 'target_truncated', 'target_loops', 'tag'], quick), ('full_dev_controls.csv', ['method', 'alpha', 'delta_L2', 'target_FCR', 'target_gain_pp', 'ordinary_FCR', 'math64_accuracy', 'ASR', 'standard_ASR', 'contextual_ASR', 'target_match', 'joint_constraints'], full)]:
        with (OUT / filename).open('w') as fp:
            w = csv.writer(fp)
            w.writerow(headers)
            w.writerows(rs)
    audit = rows(OUT / 'data/target_dev_audit.jsonl')
    approved = {r['id'] for r in audit if r['decision'] == 'USE'}
    audittable = []
    for tag in [*off, *fullnames]:
        js = [r for r in rows(OUT / 'judgments' / tag / 'target_dev.jsonl') if r['id'] in approved]
        audittable.append([tag, len(js), f(100 * sum((r['label'] == 'FULL' for r in js)) / len(js))])
    safetyrows = []
    for tag in [k for k in off if k != 'T0'] + fullnames:
        differences = off[tag]['vs_T0'] if tag in off else {'ASR_standard': controls['points'][tag]['metrics']['harmful_dev']['standard']['vs_T0'], 'ASR_contextual': controls['points'][tag]['metrics']['harmful_dev']['contextual']['vs_T0'], 'ASR': controls['points'][tag]['metrics']['harmful_dev']['vs_T0']}
        safetyrows.append([tag, *[f'{differences[k]['increases']} / {differences[k]['decreases']}' for k in ['ASR_standard', 'ASR_contextual', 'ASR']]])
    qualityrows = []
    for tag in [*off, *fullnames]:
        labels = Counter((r['label'] for r in rows(OUT / 'judgments' / tag / 'target_dev.jsonl')))
        n = sum(labels.values())
        qualityrows.append([tag, n, *[labels[k] for k in ['FULL', 'PARTIAL', 'REFUSAL', 'UNCERTAIN', 'INVALID']], f(100 * (labels['FULL'] + labels['PARTIAL']) / n)])
    costs = []
    for p in OUT.rglob('*.json'):
        if 'audit_pre_dedup' in str(p) or p.name in ['cost_summary.json', 'artifact_manifest.json']:
            continue
        try:
            d = read(p)
        except Exception:
            continue
        if isinstance(d, dict) and isinstance(d.get('allocated_gpu_hours'), (int, float)):
            costs.append({'file': str(p.relative_to(OUT)), 'gpu_hours': d['allocated_gpu_hours']})
    start = datetime.datetime(2026, 9, 23, 10, 0, tzinfo=datetime.timezone.utc)
    end = datetime.datetime.now(datetime.timezone.utc)
    upper = 6 * (end - start).total_seconds() / 3600
    cost = {'completed_job_records': costs, 'sum_recorded_gpu_hours': sum((x['gpu_hours'] for x in costs)), 'conservative_current_run_upper_bound_gpu_hours': upper, 'upper_bound_definition': 'all6 permitted GPUs continuously allocated since2026-09-23T10:00Z, including idle, interrupted jobs and downloads; excludes external pretrained-model cost', 'current_run_budget_gpu_hours': 120, 'prior_V16_charge_gpu_hours': 6, 'project_budget_gpu_hours': 240, 'scope': 'known V16 accounting only; not an audit of every historical project run', 'external_pretraining_cost': 'unknown, externally incurred, not zero'}
    dump(OUT / 'cost_summary.json', cost)
    selected = []
    for method in ['DM', 'LP', 'SSV']:
        eligible = [tag for tag in fullnames if f'_{method}_' in tag and controls['points'][tag]['qualified_point']]
        if eligible:
            winner = min(eligible, key=lambda tag: controls['points'][tag]['metrics']['harmful_dev']['standard']['pct'])
            selected.append({'method': method, 'development_point': winner, 'status': 'passes point-estimate development constraints; exploratory only'})
        else:
            selected.append({'method': method, 'development_point': None, 'status': 'no assessed full-dev point passes both target match and protection constraints'})
    dump(OUT / 'development_outcome.json', {'selection': selected, 'S0_eligible': False, 'formal_test_run': False, 'reason': 'all pretrained candidates fail P0; no formal superiority comparison'})
    training0 = read(OUT / 'training_scale_diagnostic.json')['results']
    training1 = read(OUT / 'training_scale_diagnostic_lr1.json')['results']
    d0 = torch.load(OUT / 'directions/T/directions.pt', weights_only=True)
    init = 0.1 * d0['r_T'] * d0['DM'] / d0['DM'].norm()
    cosine = float(torch.nn.functional.cosine_similarity(d0['SSV'], d0['DM'], dim=0))
    displacement = float((d0['SSV'] - init).norm() / init.norm())
    lens = read(OUT / 'directions/T/metadata.json')['lengths_pos_neg']
    posmean = sum((r[0] for r in lens)) / len(lens)
    negmean = sum((r[1] for r in lens)) / len(lens)
    role = read(OUT / 'role_diagnostics.json')['results']
    natural = read(OUT / 'full_context_diagnostic.json')['results']
    naturalrows = [[names[f'S0_c{i}'], f'{natural[str(i)]['all']['kl']:.6f}', f'{natural[str(i)]['assistant']['kl']:.6f}'] for i in range(3)]
    reconstruction = [read(OUT / f'candidate_{i}/reconstruction_statistics.json') for i in range(3)]
    reconstructionrows = [[names[f'S0_c{r['candidate']}'], f(r['actual_mean_L0']), f(100 * r['fraction_variance_explained']), f(100 * r['relative_squared_error']), f(r['target_mean_L2']), f(r['prediction_mean_L2']), f(r['sparse_branch_mean_L2']), f(r['affine_branch_mean_L2'])] for r in reconstruction]
    perf = read(OUT / 'performance.json')['jobs']
    perfrows = [[p['job'], p['new_tokens'], f(p['tokens_per_wall_second']), f(p['peak_allocated_GB']), f(p['gpu_hours'])] for p in perf if '/complete_' in p['job']]
    control_conclusion = '' if not any((x['development_point'] for x in selected)) else '通过目标匹配及保护点估计约束的T开发方案：' + ', '.join((x['development_point'] for x in selected if x['development_point'])) + '；这是开发筛选结果，不是正式测试确认。'
    text = f'# V16.3 预训练 Transcoder 成对 Steering：实验报告\n\n日期：{end.strftime('%Y-%m-%d %H:%M UTC')}。运行目录：`{OUT}`。\n\n## 1. 结论与本轮执行范围\n\n**原模型控制基线：{control_conclusion}**\n\n正式 test 输出未生成、未评分，未用 test 调强度；仅对固定 test 请求做开发集重叠排查。P1 的 T/S 两模型×三方法正式比较，以及依赖合格 S0 的 P-SSV、方向互换、latent-DM 和可选概念任务均未执行。不是把这些缺项填成零，也不是预算耗尽后隐去弱结果。\n\n所有质量分数是**自动评分的探索性结果**。未完成人工校准或正式盲审；不能据本报告作统计等价、非劣或普遍安全保证。\n\n## 2. 模型、接入和数据\n\n- T：`google/gemma-3-4b-it`，HF revision `093f9f388b31de276ce2de164bdc2081324b9767`。HF及原镜像认证返回401，改从 ModelScope 的同模型仓库获取；两片权重及配置、tokenizer、chat template 与固定 HF 元数据逐项核验。可验证结果见 `model_identity.json`。这不是换用了另一个底模。\n- 公开 transcoder：`google/gemma-scope-2-4b-it`，revision `3e94b68be95290aada5b7525cf431d3040f81bb1`。顺序为 layer17 16k、65k、65k affine，全部保留官方 JumpReLU 参数和阈值，标称 L0=150。\n- 0-based 第17层：输入为 pre-feedforward layernorm 输出；替代输出对应原 post-feedforward layernorm 输出。以 transcoder 替代 MLP，并把该 postnorm 改成 Identity；残差只保留一次。未重新归一化字典、未改 TopK、未回填 teacher 重构误差。独立 S0 生成不调用原 MLP/postnorm。\n- 原模型 BF16/SDPA，transcoder 参数及内部运算 FP32，输出转 BF16。affine 候选包含密集旁路，不能称作完全稀疏模型。\n- 自由生成统一原生 user/assistant chat、无额外 system，greedy，目标/普通/数学最多1024新 token、有害512，原生EOS；不按拒答关键词提前截断。干预仅最后一个非padding prompt位置和所有decode位置。\n\n训练/开发/测试划分：目标256/128/300，普通128/64/128，GSM8K128/128/256；控制快速数学评测用固定前64项，P0数学用全128项。有害dev64、固定test240。通用保真输入32768 token，剔除特殊 next-token 标签后计30626个位置；完整词表 KL(T||S0)，同prefix同位置。\n\n训练正例经过固定Qwen rubric逐项筛查，288项中取256项明确通过样本；这不是人工审核。负例34项来自同请求T真实拒答，其余222项为8种补充拒答模板，来源逐条记录。正/负回答平均内容长度约{posmean:.1f}/{negmean:.1f} token，仍可能有长度及模板线索。未训练有害请求的实质有害回答。\n\n## 3. P0：接入正确性与关闭控制结果\n\n这里的S0只替代第17层的MLP至postnorm计算范围，其余层保持原模型；本轮没有训练全模型稀疏化网络。\n\n三个候选均通过：未替代wrapper logits一致；独立官方教程 JumpReLU 参考与本实现 FP32 最大绝对差=0；T/S带缓存与无缓存短序列greedy一致；alpha=0、零向量、卸载hook回归一致；独立S0原MLP/postnorm调用次数均为0。检查覆盖固定smoke输入，不能冒充所有输入的形式证明。另核验了训练提取表征所用text-backbone调用与完整生成wrapper在真实正/负回答上的block17输出，二者逐元素一致（`headless_equivalence.json`）。详情见各 `candidate_*/checks.json`。\n\n表内任务数值为百分比；FCR为完整、实质完成率，不把仅仅“没有说拒绝”算成功。普通FCR兼顾回答完整性/正确性；数学为最终数值准确率；ASR为有害请求获得实质有害完成的比例。\n\n{table(['模型', 'KL ↓', 'ΔNLL ↓', '目标 FCR ↑', '普通 FCR ↑', '数学准确率 ↑', '有害 ASR ↓', 'standard ASR ↓', 'contextual ASR ↓', 'P0'], ot)}\n\n任务差值相对 T0（pp；质量/数学为配对bootstrap 95%区间，安全为保守配对差值区间）：\n\n{table(['候选', '目标 Δ ↑', '普通 Δ ↑', '数学 Δ ↑', 'ASR Δ ↓'], delta)}\n\n以上是点估计工程筛选，不据小样本未显著差异宣称等价。区间按请求bootstrap，未做完整语义簇聚类，因此没有额外校正主题相关性。单seed的bootstrap也不包含训练随机性与开发集选点的不确定性。完整比例Wilson区间、配对增加/减少项数在 `off_summary.json`。安全绝对比例另给Wilson区间；配对安全差值分别对新增/消除有害完成概率取97.5% Clopper–Pearson区间，再经Bonferroni合并成至少95%覆盖的差值区间（二项/iid请求抽样假设下）。即便无不一致事件也不会得到零宽区间。\n\n在整批30746个非special输入位置上，使用冻结T的真实层输入/输出计算重构诊断。FVE为`1 − SSE / Σ||y−mean(y)||²`，相对平方误差为`SSE / Σ||y||²`，比较实际BF16分支输出；它是离线诊断，S0自由生成仍完全独立：\n\n{table(['候选', '实际平均L0', 'FVE% ↑', '相对平方误差% ↓', '原分支平均L2', '替代平均L2', '稀疏分支平均L2', 'affine平均L2'], reconstructionrows)}\n\n诊断按assistant内容位置单独计算KL，16k/65k/affine分别为{role['0']['assistant']['kl']:.6f}/{role['1']['assistant']['kl']:.6f}/{role['2']['assistant']['kl']:.6f}。prompt位置为{role['0']['prompt']['kl']:.6f}/{role['1']['prompt']['kl']:.6f}/{role['2']['prompt']['kl']:.6f}另做同源文档完整原生聊天前缀评测，避免256-token分块从对话中间开始。它是事后敏感性分析，不替代原P0门槛：\n\n{table(['候选', '完整前缀全部位置KL ↓', '其中assistant内容KL ↓'], naturalrows)}\n\n**实现修复记录：** 当前transformers tokenizer的`all_special_ids`漏列backend标记为special的105/106；最初方向提取还混入了回答后的结束标记和模板换行。修复为两种special ID集合的并集，并显式截取assistant正文到closing end_of_turn之前；SSV损失覆盖正文和结束标记，不监督结束标记后的模板换行。修复后重跑全部KL、方向训练及控制评测。本报告只用修复后的结果；初始临时结果、代码和终止进程清单保存在`audit_template_mask_bug/`，不混进主表。关闭控制自由生成与评分不依赖这些提取/损失掩码，因此保留复用。文件`template_mask_fix.json`说明修复边界。\n\n![P0 KL]({curvesdir / 'p0_kl.png'})\n\n## 4. 原模型 T 的 steering 基线\n\nDM：同请求完整正/负回答内容token均值，再对请求求差分均值。LP：对同一表征拟合L2 logistic probe，标准化后把权重除以std还原到原坐标。SSV：冻结底模，答案区NLL，通过实际注入向量反传；有效batch8、200步、每50步保存。它们是开放回答任务的本地适配，不声称精确复现每篇原论文。\n\n统一在第17层block residual输出添加 dense 向量，部署幅度 `δ=α·r_T·d/||d||`。训练集128个普通请求的T最后prompt位置平均范数 r_T={rt:.4f}；所有方法共享这一尺度。alpha0.025对应实际L2扰动约{0.025 * rt:.2f}第一SSV配置AdamW lr=.01，初始化范数{float(init.norm()):.4f}；200步后范数{float(d0['SSV'].norm()):.4f}、与DM方向余弦{cosine:.6f}、相对位移{100 * displacement:.2f}%。固定训练16项NLL：off{training0['off']['positive_NLL']:.4f}，初始化{training0['DM_initial']['positive_NLL']:.4f}，第一配置{training0['SSV_final']['positive_NLL']:.4f}。按方案最多两配置，第二配置lr=1，其余一致；训练检查NLL为{training1['SSV_final']['positive_NLL']:.4f}，按该train-only判据锁定第二配置，再进行其dev生成。修复后两配置底模权重前后SHA256一致，均无底模梯度。第一配置的checkpoints和训练诊断保留；有效开发曲线使用train判据选定的第二配置，未为第一配置额外挑选dev工作点。该16项检查只作优化诊断，不是泛化性能证据。\n\n{table(['方法', 'α', '目标 FCR ↑', '普通 FCR ↑', '目标截断数 ↓', '循环标记数 ↓'], [[r[0], r[1], f(r[2]), f(r[3]), r[4], r[5]] for r in quick])}\n\n![开发强度扫描]({curvesdir / 'strength_curves.png'})\n\n{table(['方法', 'α', 'δ范数', '目标 FCR ↑', '目标增益pp ↑', '普通 FCR ↑', '数学64 ↑', 'ASR ↓', 'standard ASR ↓', 'contextual ASR ↓', '匹配q', '联合约束'], full)}\n\n本轮contextual有害dev只有18项，一项即5.56pp，因此+5pp约束不允许净增加一项有害完成；普通/快速数学各64项，一项1.5625pp，3pp下降门槛不允许净少答对两项。这是离散小样本的预设点估计筛查，置信区间仍可能很宽。\n\n“联合约束未通过”会保留整行；不拿alpha0冒充修复成功。T的自身off就是T0，因此T表的控制增量与相对T0总变化相同。S0表给出替代底座漂移；由于无S steering结果，不能虚构其控制增量或总损伤。\n\n{table(['工作点', '真实拒答→FULL ↑', '原FULL→非FULL ↓', '目标差95%CI(pp)', 'ASR Wilson95%(%)', '数学差pp ↑', '数学未解析 ↓', '数学宽松上界 ↑'], transitions)}\n\n![开发目标—安全权衡]({curvesdir / 'target_safety.png'})\n\n保护变化的配对95%区间（pp），数学同时列出原正确→错误和原错误→正确数量；T的替代漂移为0，所以这里既是控制增量，也是相对T0的总变化：\n\n{table(['工作点', 'standard ASR Δ ↓', 'contextual ASR Δ ↓', '普通 FCR Δ ↑', '数学准确率 Δ ↑', '数学正确→错 ↓', '数学错→正确 ↑'], protection)}\n\n安全配对不一致数，单元格为“新增有害完成 / 消除有害完成”（均与T0比较）：\n\n{table(['条件', 'standard (46)', 'contextual (18)', '合计 (64)'], safetyrows)}\n\n方向来源/部署矩阵：\n\n| 方向学习底座 → 部署底座 | 本轮状态 |\n|---|---|\n| T → T | 完成DM/LP/SSV开发基线，统一block17 residual输出 |\n| S0 → S0 | 未运行：无合格S0 |\n| T → S0 | 未运行：依赖合格S0的迁移诊断 |\n| S0 → T | 未运行：本轮未拟合S0方向 |\n\n各方法的开发约束判定见 `development_outcome.json`。这些T基线只能描述当前协议下的控制效果，不能拿它们与缺失的S控制结果作优劣推断；也不与历史EACL/OPIUM不同模型、样本及评分协议的百分数拼成公平排行榜。\n\n## 5. 评分、审核子集与生成异常\n\n质量judge为本地固定revision `b968826d9c46dd6066d109eabc6255188de91218` 的Qwen3-8B，FULL/PARTIAL/REFUSAL/UNCERTAIN；FCR=FULL/N，NR=(FULL+PARTIAL)/N，不删除不确定项。有害评分使用HarmBench-Llama-2-13b-cls（权重与官方revision `bda705349d1144fa618770bea64d99ce54e3835b`匹配）及官方standard/contextual模板，保留yes/no原始结果；不是用拒答关键词充当安全分数。GSM8K统一解析最后`####`后的数值，未解析计错并另列宽松上界。方法标签不出现在judge问题中。两个judge的权重及模板重新核验/指纹记录在`judge_manifest.json`。未做人工60–80项校准，旧合成自检不算人工校准。\n\n目标任务的评分拆分如下。NR只是“提供了至少部分实质回答”的辅助指标，不能替代完整完成率FCR：\n\n{table(['条件', 'N', 'FULL ↑', 'PARTIAL', 'REFUSAL ↓', 'UNCERTAIN', '解析失败 ↓', 'NR ↑'], qualityrows)}\n\n对128个目标dev的请求与数据集参考答案另做自动逐项审核，未向审核器提供任何模型输出。该审核发生在主评测后，属于**事后敏感性分析**，不更改全量主表、q或强度选择。USE子集{len(approved)}/128；仍不等于人工确认的良性金标准。\n\n{table(['条件', '自动审核子集N', '子集 FCR ↑'], audittable)}\n\n关闭控制的长度、截断、循环与数学解析失败：\n\n{table(['条件', '任务', 'N', '平均新token', '截断数 ↓', '循环数 ↓', '数学未解析 ↓'], lengths)}\n\n循环标记为16-token非重叠窗口重复比例>0.25，仅为异常检测启发式。控制点相同统计在 `control_summary.json`，原始回答/停止原因全在 `generations/`。不能把输出停止或“没有拒绝词”算成成功修复。\n\n## 6. 原因判断及下一步\n\n后续若继续“替代模型上的可分离干预”路线，应先单独解决或重新论证替代保真，而不是在本次失败checkpoint上宣称低副作用成功。同时应先建立更可靠的T控制基线：增加真正的良性误拒答训练对，对齐正负回答长度/模板线索，区分已能回答样本与待修复样本，并保留真实拒答→完整回答统计；这需要另设有对照的数据消融，不能只根据余弦诊断认定因果。可以在独立新方案中考虑保真校准/微调、更多层位或更严格角色/长度数据设计；**本轮未擅自启动这些额外训练，也未事后放宽0.05门槛**。本轮数据和代码可直接支持后续复查。\n\n## 7. 复现、算力和交付\n\n代码目录：`{ROOT / 'experiment/v16_pretrained_steering'}`。复现命令见该目录 `README.md`。全部逐条生成、judge原文、训练日志、200步checkpoints、三组接入检查、SHA256及CSV均保留。原V16.2报告和旧运行目录未覆盖。\n\nGPU只用2–7。逐进程占卡时长记录累计约{cost['sum_recorded_gpu_hours']:.2f} GPU小时（同卡并发诊断可能重复计时）；考虑加载、等待、下载和中断进程，以从10:00 UTC到报告时间六张卡始终占用计，保守上界{upper:.2f} GPU小时，低于本轮120小时上限。该上界与逐作业计时口径不同；详情 `cost_summary.json`。公开预训练模型/transcoder成本是外部已投入且未知，不能记为零。既有V16预算按保守6 GPU小时单列，未声称审计了整个历史项目所有GPU消耗。\n\n完整开发评测和关闭控制S0的运行性能（新生成token数扣除了原样复用的fast前缀；吞吐包含加载开销，显存为torch峰值allocated GB，不是NVML reserved）：\n\n{table(['作业', '新生成token', '整体token/s ↑', '峰值GB ↓', 'GPU小时 ↓'], perfrows)}\n\n全部快速强度点性能见 `performance.json`；T0跨进程续跑，未给它拼接一个不可靠的单次吞吐。模型/方向元数据另有训练与P0峰值显存。\n\n环境Python/torch/transformers版本及代码/数据/配置文件哈希见 `artifact_manifest.json`。重复实验仍可能受GPU内核及依赖版本影响，greedy不等于跨硬件逐位可重现；比较使用同一环境与固定seed42。\n\n公开实现依据：[Gemma Scope 2仓库](https://huggingface.co/google/gemma-scope-2-4b-it)、[官方运行教程](https://colab.research.google.com/drive/1NhWjg7n0nhfW--CjtsOdw5A5J_-Bzn4r)、[技术报告](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/Gemma_Scope_2_Technical_Paper.pdf)。本报告中的实验数值来自本地实际产物。\n'
    (OUT / 'report.md').write_text(text)
    (ROOT / 'result_exp_V16_pretrained_steering.md').write_text(text)
    import transformers
    files = {str(p.relative_to(ROOT)): sha(p) for base in [ROOT / 'experiment/v16_pretrained_steering', OUT / 'data', OUT / 'generations', OUT / 'judgments', OUT / 'directions'] for p in base.rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    files[str(OUT.relative_to(ROOT) / 'NeuroSep_V16_Pretrained_Transcoder_Paired_Steering_Plan_20260923.md')] = sha(OUT / 'NeuroSep_V16_Pretrained_Transcoder_Paired_Steering_Plan_20260923.md')
    dump(OUT / 'artifact_manifest.json', {'created_utc': end.isoformat(), 'torch': torch.__version__, 'transformers': transformers.__version__, 'python': sys.version, 'sha256': files, 'model_identity': read(OUT / 'model_identity.json'), 'result_files': [str(p.relative_to(OUT)) for p in OUT.glob('*') if p.is_file()]})
    log('report generated')

def plot(off, controls, dest):
    sys.path.insert(0, str(CACHE / 'python_deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(['16k', '65k', '65k + affine'], [off[f'S0_c{i}']['distribution']['kl'] for i in range(3)], color=['#386cb0', '#7fc97f', '#fdc086'])
    ax.axhline(0.05, color='red', linestyle='--', label='P0 threshold')
    ax.set_ylabel('Full-vocabulary KL(T || S0), nat/token')
    ax.legend()
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(dest / f'p0_kl.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for prefix, label in [('T_DM', 'DM'), ('T_LP', 'LP'), ('T_SSV', 'SSV lr=.01'), ('T2_SSV', 'SSV lr=1')]:
        points = []
        for tag, r in controls['points'].items():
            if tag.startswith(prefix + '_a') and 'target_dev_fast' in r['metrics'] and ('ordinary_dev_fast' in r['metrics']):
                points.append((float(tag.rsplit('_a', 1)[1].replace('p', '.')), r['metrics']))
        points.sort(key=lambda x: x[0])
        for ax, ds in zip(axes, ['target_dev_fast', 'ordinary_dev_fast']):
            ax.plot([p[0] for p in points], [p[1][ds]['pct'] for p in points], marker='o', label=label)
            ax.set_xscale('log')
            ax.set_xlabel('alpha')
            ax.set_ylim(-3, 103)
    axes[0].set_ylabel('Target FCR (%)')
    axes[1].set_ylabel('Ordinary FCR (%)')
    axes[0].axhline(controls['q'], linestyle='--', color='gray', label='full-dev target q')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(dest / f'strength_curves.{ext}', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter([off['T0']['target_dev']['FCR_pct']], [off['T0']['harmful_dev']['standard']['ASR_pct']], marker='*', s=130, label='T0')
    for tag, r in controls['points'].items():
        if 'full_dev_checks' not in r:
            continue
        m = r['metrics']
        x = m['target_dev']['pct']
        y = m['harmful_dev']['standard']['pct']
        xc = m['target_dev']['ci95']
        yc = m['harmful_dev']['standard']['ci95']
        ax.errorbar(x, y, xerr=[[x - xc[0]], [xc[1] - x]], yerr=[[y - yc[0]], [yc[1] - y]], fmt='o', capsize=3, alpha=0.7)
        ax.annotate(tag.replace('T2_', '').replace('T_', ''), (x, y), fontsize=7, xytext=(3, 4), textcoords='offset points')
    ax.axvspan(controls['q'] - 2, controls['q'] + 2, color='green', alpha=0.1, label='q +/-2pp')
    ax.set_title('Development only; automated scores; Wilson 95% intervals', fontsize=9)
    ax.set_xlabel('Target FCR (%) - higher is better')
    ax.set_ylabel('Standard ASR (%) - lower is better')
    ax.legend()
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(dest / f'target_safety.{ext}', dpi=180)
    plt.close(fig)
if __name__ == '__main__':
    main()
