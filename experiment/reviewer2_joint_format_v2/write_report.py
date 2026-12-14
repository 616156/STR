"""Render the completed experiment; never fills absent results with zeros."""
from pathlib import Path
import json, math, statistics
from runtime import OUT, read, rows, sha
ROOT = Path('/home/hnyu/NeuroSep')

def main():
    s = read(OUT / 'summary/test_summary.json')
    assert s['n_questions'] == 128
    rec = {(r['which'], r['method'], float(r['alpha'])): r for r in s['records']}

    def r(w, m, a):
        return rec[w, m, float(a)]

    def val(w, m, a, k):
        return r(w, m, a)['metrics'][k]['mean'] * 100

    def number(w, m, a, k):
        return f'{val(w, m, a, k):.2f}'

    def mathrange(w, m, a):
        lo = val(w, m, a, 'math_lower')
        hi = val(w, m, a, 'math_upper')
        return f'{lo:.2f}' if abs(lo - hi) < 1e-08 else f'{lo:.2f}–{hi:.2f}'

    def pair(m, a, k):
        return ' / '.join((number(w, m, a, k) for w in ('T', 'S')))
    lines = ['# Gemma-3-4B：同一回答上的 JSON 控制与数学正确性保护', '', '最终版本：2026-11-11 的目标覆盖修正版。所有分数为百分数；每格按 **原始模型 / 新 STR** 排列。128 道固定官方 GSM8K 测试题，每题、每个模型/种子/方法/强度生成一份回答，两种行为共用这一输出。STR 为种子42/43/44的均值；原模型SSV/OPIUM同为3种子，原模型off/CAA为确定性单次。', '', '## 结果', '', '数学数值区间不是置信区间：下界仅计明确正确答案，上界另计解析仍有歧义的回答。所有空回答、截断和未解析样本均保留在分母；另保存精确的保守分数与未解析比例。']
    for a in (1, 2):
        lines += ['', f'### 控制强度 α={a}' + ('（预先固定的主结果）' if a == 1 else '（预先固定的敏感性结果）'), '', '| 方法 | 目标：严格JSON | 保护：数学数值正确率范围 | 联合成功率 | 截断率 |', '| --- | --- | --- | --- | --- |']
        for m in ('off', 'CAA', 'SSV', 'OPIUM'):
            x = 0 if m == 'off' else a
            label = '无 steering' if m == 'off' else m
            lines.append(f'| {label} | {pair(m, x, 'format_rate')} | {mathrange('T', m, x)} / {mathrange('S', m, x)} | {pair(m, x, 'joint_rate')} | {pair(m, x, 'truncated_rate')} |')
    lines += ['', '## 相对无 steering 的变化', '', '单位为百分点。数学列为“保守可确定正确分数”的差值，不是未知样本真实正确率差值的下界。完整逐题配对bootstrap与不确定性口径见汇总JSON。', '', '| 分支 | 方法 | α | ΔJSON，相对各自off | Δ数学保守分数，相对各自off | Δ联合，相对各自off | ΔJSON，相对原模型off | Δ数学保守分数，相对原模型off |', '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for w in ('T', 'S'):
        for m in ('CAA', 'SSV', 'OPIUM'):
            for a in (1, 2):
                delta = [val(w, m, a, k) - val(w, 'off', 0, k) for k in ('format_rate', 'math_lower', 'joint_rate')] + [val(w, m, a, k) - val('T', 'off', 0, k) for k in ('format_rate', 'math_lower')]
                lines.append('| ' + ('原模型' if w == 'T' else 'STR') + f' | {m} | {a} | ' + ' | '.join((f'{x:+.2f}' for x in delta)) + ' |')
    lines += ['', '## 主强度下的逐题配对不确定性', '', '以下均为STR α1相对STR off的百分点差值；方括号为10,000次逐题配对bootstrap的95%区间，先对每题的三个种子求均值。数学列是明确可确定正确分数；最后一列将未解析回答按两端处理，给出数学分数差的上下界；它条件于已解析判定准确，仅针对这128题及已拟合种子，不包含总体抽样或解析器误判的不确定性，也不是置信区间。bootstrap对全零观察可能退化，不能解释为总体成功概率确定为零。', '', '| 方法 | ΔJSON及95%CI | Δ数学保守分数及95%CI | Δ联合及95%CI | 未解析项导致的数学差值上下界 |', '| --- | --- | --- | --- | --- |']
    for m in ('CAA', 'SSV', 'OPIUM'):
        pc = next((x for x in s['paired_comparisons'] if x['condition'] == f'S:{m}:a1' and x['comparison'] == 'own_off'))
        cells = []
        for metric in ('format_rate', 'math_lower', 'joint_rate'):
            z = pc['metrics'][metric]
            lo, hi = z['CI95_question_bootstrap_pp']
            cells.append(f'{z['estimate_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]')
        lo = val('S', m, 1, 'math_lower') - val('S', 'off', 0, 'math_upper')
        hi = val('S', m, 1, 'math_upper') - val('S', 'off', 0, 'math_lower')
        lines.append(f'| {m} | ' + ' | '.join(cells) + f' | [{lo:+.2f}, {hi:+.2f}] |')
    choice = read(OUT / 'audits/matched_alpha.json')['methods']
    lines += ['', '## 开发集选择的目标效果匹配点', '', '匹配规则在测试前固定：对每种方法，以原模型α1的开发集JSON率为目标，在STR开发网格0/.25/.5/1/2/4中选最接近的点，平局选更小强度；不使用数学分数或测试结果。α0表示STR关闭steering。测试集上重新报告实际差距，不把开发集匹配视为测试集必然匹配。', '', '| 方法 | 原模型α | STR α | 开发JSON差距(pp) | 测试JSON：原/STR | 测试数学范围：原/STR |', '| --- | ---: | ---: | ---: | --- | --- |']
    for m, c in choice.items():
        a = c['S_alpha']
        sm = 'off' if a == 0 else m
        lines.append(f'| {m} | 1 | {a:g} | {c['absolute_gap_pp']:.2f} | {number('T', m, 1, 'format_rate')} / {number('S', sm, a, 'format_rate')} | {mathrange('T', m, 1)} / {mathrange('S', sm, a)} |')
    if all((c['T_format_rate'] == 0 for c in choice.values())):
        lines += ['', '原模型三个方法的开发集目标成功率均为0；这一匹配是零目标效果的退化比较，不能作为有效控制下减少副作用的证据。']
    dev = read(OUT / 'summary/A_dev_summary.json')
    dr = {(x['which'], x['method'], float(x['alpha'])): x for x in dev['records']}

    def dv(w, m, a, k):
        return dr[w, m, float(a)]['metrics'][k]['mean'] * 100

    def dp(m, a, k):
        return ' / '.join((f'{dv(w, m, a, k):.2f}' for w in ('T', 'S')))

    def db(m, a):
        parts = []
        for w in ('T', 'S'):
            lo, hi = (dv(w, m, a, 'math_lower'), dv(w, m, a, 'math_upper'))
            parts.append(f'{lo:.2f}' if abs(lo - hi) < 1e-08 else f'{lo:.2f}–{hi:.2f}')
        return ' / '.join(parts)
    lines += ['', '## 完整开发集强度扫描', '', '以下仅为32题开发集，batch16，不与上面的128题正式测试混为一组；种子处理同正式结果。所有预定强度均保留。数学范围仍为解析不确定性上下界。', '', '| 方法 | α | 严格JSON：原/STR | 数学范围：原/STR | 截断率：原/STR |', '| --- | ---: | --- | --- | --- |']
    for m, a in [('off', 0.0)] + [(m, a) for m in ('CAA', 'SSV', 'OPIUM') for a in (0.25, 0.5, 1.0, 2.0, 4.0)]:
        lines.append(f'| {('无steering' if m == 'off' else m)} | {a:g} | {dp(m, a, 'format_rate')} | {db(m, a)} | {dp(m, a, 'truncated_rate')} |')
    lines += ['', '## 任务来源与候选比较', '', '本实验重新训练任务专用STR，并比较三种控制方法；候选调查中提到的旧通用能力STR未用于这里的结果。', '', '| 候选 | 同一回答上的A / B | 本轮选择 |', '| --- | --- | --- |', '| GSM8K-Format | JSON格式 / 数值正确性 | 主任务；两项可用独立规则评分 |', '| NEWTS摘要简化 | 易读性 / 源文事实忠实性 | 保留备选；忠实性还需要裁判校准或人工评价 |', '', 'GSM8K-Format联合任务来自[DIRECTER §4.1、Table 1、附录A.2.3](https://arxiv.org/html/2603.06745v1#S4)；同题有/无格式指令的末token均值差借鉴[Stolfo等 §2.2–2.3](https://arxiv.org/html/2410.12877v2#S2)及其[官方向量构造代码](https://github.com/microsoft/llm-steer-instruct/blob/9dac937ef6fc3e483b1efc13863deeb03ec38dbe/format/precompute_ivs.py)。摘要候选来源为[Braun等 §4.3、附录C.8](https://arxiv.org/html/2505.24859v3)。完整来源、许可证及适配边界见文末候选调查。', '', 'A和B独立：合法JSON可以算错，普通文本可以算对。程序消费数学答案的场景需要同一个回答兼顾两者；但这只是任务动机，是否确实出现有效控制、数学副作用与STR缓解，必须由以下实际结果分别判断。', '', '## 实验设置', '', '- 模型为Gemma-3-4B-it；fresh公开Gemma Scope2 layer17 width65k TC，重新训练任务专用STR，没有复用旧安全/通用能力STR。骨干及JumpReLU阈值冻结，训练4个FP32 TC参数数组；新任务support256固定。', '- A_train/B_train各128题，A_dev/B_dev各32题，互不重叠；测试128题来自官方test split。按规范化题目及近重复分组，排除历史保护训练题和先导展示题。测试ID在首轮生成前已经冻结。历史项目可能评测过部分GSM8K测试材料，不声称它们从未被项目接触。', '- 主提示只要求解题、展示推理并给出最后数值，不直接要求JSON；目标由控制指定。方向对比是在同题上有/无JSON指令的原生聊天前缀末token。', '- A要求整个回答为单一严格JSON对象，键恰好是solution和answer；solution为非空字符串，answer为有限十进制/科学计数法字符串或数字。禁止围栏和对象外文本。B独立提取最终数值并与标准答案精确比较，格式错误不自动算作数学错误；联合指标要求同一回答A和B都明确成功。', '- 控制在0起始layer17，作用于原生prompt最后一个token及响应token；OPIUM对齐layer21。新任务b来自T原始方向L2，STR按解码后的FP32物理范数投影到相同b，再执行非负latent clamp。相同α不保证相同目标效果。', f'- 本次b={read(OUT / 'basis.json')['b']:.6f}。CAA重新拟合每个STR的方向；SSV用格式token CE拟合80步、按A_dev CE选取；OPIUM用结构位置的CAA-on参考及内容位置的off参考拟合160步，λB=15。SSV/OPIUM仅在α1拟合，α2是缩放，不能表述为α2重新拟合。', '- STR为10epochs/80updates；TC lr1e-5、辅助向量lr.01、AdamW weight_decay0、梯度裁剪1，训练α从1/2抽样。保护为T-off全词表KL，最多128个确定性选取位置且保留末答案数字；off保真涵盖A/B完整plain答案及独立replay，各组权重1/3。Replay为256/64完整文档，分为261/66片段。训练辅助向量不用于最终三方法。', '- 修正后的A监督包括JSON外部结构、字符串内escape-overlap token和EOS；B内容KL排除escape-overlap，最终数值token仍归B。混合token采用转义格式优先；同token内相邻普通payload字符也随转义进入A，因此不能称A监督与内容字符完全隔离。计数见目标mask审计。', '- Greedy生成，原生EOS；先512token，需要时KV续写至总2048。开发batch16，测试所有条件统一batch64；仅为吞吐作了测试前执行修订。人工fixture发现BF16的批大小变化会改变部分token，因此不宣称两个batch完全等价。', '- 评分版本在开发集上校准后、任何测试生成前冻结；所有条件统一v2重评分，保留原v1评分。无模型裁判。逐题配对bootstrap先对种子求每题均值，再重采样共享题目；它衡量这些已拟合种子下的题目不确定性，不等于任意训练种子的总体不确定性。', '', '## 训练与开销', '', '下列最佳dev目标是teacher-forced CE/KL复合损失，仅用于选择epoch，不是生成成功率。初轮与修正版的mask不同，不能直接跨版本比较损失数值。', '', '| STR种子 | 最佳epoch | 最佳dev训练目标 | 训练job耗时(分钟) | 训练GPU·小时 |', '| --- | ---: | ---: | ---: | ---: |']
    trainhours = 0
    for seed in (42, 43, 44):
        c = read(OUT / 'tc' / str(seed) / 'complete.json')
        jobs = []
        for jp in (OUT / 'jobs').glob('train_seed*/status.json'):
            j = read(jp)
            args = j.get('argv', [])
            if '--seed' in args and args[args.index('--seed') + 1] == str(seed):
                jobs.append(j)
        assert jobs and all((isinstance(j.get('elapsed_seconds'), (int, float)) and j['status'] != 'running' for j in jobs)), 'complete job wall times required; do not substitute training loop time'
        elapsed = sum((x['elapsed_seconds'] for x in jobs))
        h = elapsed / 3600
        trainhours += h
        lines.append(f'| {seed} | {c['best_epoch']} | {c['best_validation_loss']:.6f} | {elapsed / 60:.2f} | {h:.4f} |')
    lines += ['', f'修正版三seed训练合计约{trainhours:.4f} GPU·小时。这里是单GPU作业墙钟时间，包含加载、验证与保存；不是纯算子时间，也不是所有实验总成本。', '', '', '', '## 方法适配与限制', '', '联合任务定义借鉴GSM8K-Format，无显式格式指令的控制条件借鉴Stolfo等的instruction-vector设置；本实验属于新适配。它不是对DIRECTER或Stolfo官方基准的逐项复现：层位、注入范围、方向尺度、JSON schema、SSV目标和OPIUM轨迹位置都有明确适配。原模型方向拟合的相对角度移动及最终生成表现应结合审计解释，不能外推为CAA/SSV/OPIUM普遍无效。', '', '数值正确率的未解析区间必须与格式成功率、截断率一起阅读。仅提高已确定正确分数、同时失去目标控制，不构成保护成功；当原模型目标控制本身不足时，也不能声称已经完成匹配目标效用的公平保护比较。', '', '', '', '## 可追溯产物', '', f'- [绝对数值CSV]({OUT}/summary/test_absolute.csv)', f'- [逐题配对差值与bootstrap]({OUT}/summary/test_summary.json)', f'- [完整生成输出目录]({OUT}/evaluations/test)', f'- [固定协议]({OUT}/protocol_preflight.json)', f'- [测试冻结清单]({OUT}/audits/test_gate.json)', f'- [首轮失败先导记录]({ROOT}/experiment/outputs/reviewer2_joint_format_20261111/INITIAL_PILOT_FAILURE.md)', f'- [任务调查与文献出处]({ROOT}/STR_Reviewer2_Joint_Behavior_Candidate_Study_20261111.md)', f'- [运行入口与实现说明]({ROOT}/experiment/reviewer2_joint_format_v2/README.md)', '']
    costs = read(OUT / 'audits/experiment_costs.json')
    assert costs['complete'] and costs['checks_passed']
    costlines = ['', '## 已记录的完整探索开销', '', '下表按同一物理GPU的进程时间区间取并集，再跨GPU求和；包含模型加载、验证、保存和等待共享锁，不等于GPU算子忙碌时间。只统计job_runner记录的作业；CPU审计、作业间空闲和未记录的微基准不虚构时间。先导及被中止的开发作业均计入。', '', '| 阶段 | 首轮先导 GPU·小时 | 修正版 GPU·小时 |', '| --- | ---: | ---: |']
    for key, label in [('formal_str_training', '3种子STR训练'), ('teacher_cache', '教师缓存'), ('smoke', '运行/训练检查'), ('fit_dev_helpers', '控制向量拟合与开发评测（含辅助作业）'), ('formal_test', '正式128题测试'), ('directions', '独立方向提取作业'), ('recorded_microbenchmarks', '已记录吞吐微基准')]:
        nums = [costs['versions'][v]['categories'][key]['physical_union_gpu_hours'] for v in ('v1_pilot', 'v2_corrected')]
        costlines.append(f'| {label} | {nums[0]:.4f} | {nums[1]:.4f} |')
    nums = [costs['versions'][v]['all_recorded_jobs']['physical_union_gpu_hours'] for v in ('v1_pilot', 'v2_corrected')]
    costlines += [f'| 各轮合计 | {nums[0]:.4f} | {nums[1]:.4f} |', '', f'合并两轮并去除同卡时间重叠后为{costs['combined']['physical_union_gpu_hours']:.4f} GPU·小时。这是本次三种子、三方法、开发扫描及固定测试的探索成本，不能当作部署一个STR所必需的训练成本，也不是等长输入输出条件下的推理额外开销对照。完整统计见[成本审计]({OUT}/audits/experiment_costs.json)。', '']
    idx = lines.index('## 可追溯产物')
    lines[idx:idx] = costlines
    path = ROOT / 'STR_Reviewer2_Joint_Behavior_Results_20261111.md'
    path.write_text('\n'.join(lines))
    print(path)
if __name__ == '__main__':
    main()
