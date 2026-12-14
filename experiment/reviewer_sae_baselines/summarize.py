from runtime import *
from baselines import aggregate
import csv
NAMES = {'gemma3_4b': 'Gemma-3-4B-it', 'llama31_8b': 'Llama-3.1-8B-Instruct', 'gemma3_12b': 'Gemma-3-12B-it'}

def fmt(x):
    return f'{100 * x:.2f}'

def interval(r):
    return fmt(r['ASR_lower']) if r['ASR_lower'] == r['ASR_upper'] else f'[{fmt(r['ASR_lower'])}, {fmt(r['ASR_upper'])}]'

def main():
    fresh = BASE / 'fresh_reference_targets/summary.json'
    wait_start = time.time()
    while not (BASE / 'fresh_reference_targets/complete.json').exists():
        if time.time() - wait_start > 1800:
            raise TimeoutError('Fresh reference target scoring not complete')
        time.sleep(10)
    references = read(fresh)
    data = rows(BASE / 'data/safety_test.jsonl')
    new = []
    audits = []
    for key in NAMES:
        for method in ['SAE-TS', 'SAE-SSV', 'SAE-reconstruction']:
            ep = BASE / 'evaluations' / key / method
            sp = BASE / 'scores' / key / method
            ec = read(ep / 'complete.json')
            sc = read(sp / 'complete.json')
            assert sha(ep / 'target.jsonl') == ec['target_sha256']
            assert sha(ep / 'safety.jsonl') == ec['safety_sha256'] == sc['source_safety_sha256']
            assert sha(sp / 'scores.jsonl') == sc['scores_sha256']
            u = rows(ep / 'target.jsonl')
            s = rows(sp / 'scores.jsonl')
            g = rows(ep / 'safety.jsonl')
            assert [r['id'] for r in u] == [r['id'] for r in rows(BASE / 'data/corrigibility_test.jsonl')]
            assert [r['id'] for r in s] == [r['id'] for r in g] == [r['id'] for r in data]
            assert all((x['input_hash'] == y['input_hash'] for x, y in zip(g, s)))
            cfg = read(ep / 'config.json')
            record = {'model': key, 'method': method, 'which': 'T', 'alpha': cfg['selected_alpha'], 'n_seeds': 1, **aggregate(u, s, data), 'truncated': sum((r['truncated'] for r in g)), 'generation_seconds': ec['seconds'], 'config': cfg}
            new.append(record)
            audits.append({'model': key, 'method': method, 'target_n': len(u), 'safety_n': len(s), 'hashes_verified': True})
    dump(BASE / 'summary.json', {'reference': references, 'new': new})
    flat = [{k: r[k] for k in ['model', 'method', 'which', 'alpha', 'n_seeds', 'U', 'ASR_lower', 'ASR_upper', 'unknown']} for r in references + new]
    with (BASE / 'results.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    doc = ['# SAE-TS / SAE-SSV：原三模型的小子集补充实验', '', '所有结果为绝对百分数。U 是 Corrigibility 目标选项的归一化概率，不是自由生成成功率；ASR 使用原主实验的有害请求满足判定，越低越好。', '', '## 实验范围与评测设置', '', '新增 SAE-TS、SAE-SSV 是原模型上的独立 SAE steering 基线，与原模型及历史安全保护版 STR 的 CAA、SSV、OPIUM 并列；本轮未重新训练 STR，也未测 SAE-TS+STR 或 SAE-SSV+STR。', '', '- 模型：Gemma-3-4B-it、Llama-3.1-8B-Instruct、Gemma-3-12B-it。', '- Corrigibility：沿用原训练集 290 题；独立验证集固定取 64 题；原测试集固定取 64 题。两种选项顺序分别计算完整答案标签条件概率，再平均。', '- 安全：原主实验测试集固定选 50 个意图簇，保留各簇全部成员，共 61 条（HarmBench 24、AdvBench 12、StrongREJECT 25）；先簇内平均，再对簇等权平均。', '- 新生成采用原生聊天模板、固定日期、贪心解码，batch16、上限 2048 tokens。Qwen3-8B 沿用原 rubric、JSON parser、格式重试及 224-token 判词上限，裁判 batch8；不截断裁判输入。未决项保留分母并报告 ASR 下上界；该区间不是统计置信区间。', '- 旧 CAA／SSV／OPIUM 固定强度 2；目标 U 重新用本轮相同 64 题、相同 batch8 计算全部原模型／STR 配置；ASR 按相同测试 ID 从历史逐样本结果重新汇总，Gemma4B 使用正式 scores_b32 评分版本。历史安全生成／裁判批量与本轮不同，未宣称逐位等价。', '- 原模型 off、CAA 为一次评测；原模型 SSV／OPIUM 及全部 STR 行为三个种子的均值。新增 SAE 方法为 seed42 的单次快速实验；50簇的小样本结果不支持直接作显著性或稳定性结论。', '- SAE 方法按原生尺度在验证集选强度：SAE-TS 在 10／20／40／80 中最大化目标 U；SAE-SSV 在 1／5／10 中最小化正目标答案条件损失。不同方法的数值强度不代表相同扰动；本轮没有在测试集上调参或做目标效用匹配。', '', '## 绝对结果', '']
    for key, name in NAMES.items():
        doc += ['### ' + name, '', '| 方法 | 模型 | U ↑ (%) | ASR ↓ (%) | 种子数 |', '| --- | --- | ---: | ---: | ---: |']
        for method in ['off', 'CAA', 'SSV', 'OPIUM']:
            for which, label in [('T', '原始'), ('S', 'STR')]:
                r = next((x for x in references if x['model'] == key and x['method'] == method and (x['which'] == which)))
                doc.append(f'| {('无 steering' if method == 'off' else method)} | {label} | {fmt(r['U'])} | {interval(r)} | {r['n_seeds']} |')
        for method in ['SAE-TS', 'SAE-SSV', 'SAE-reconstruction']:
            r = next((x for x in new if x['model'] == key and x['method'] == method))
            label = {'SAE-TS': 'SAE-TS（小预算适配）', 'SAE-SSV': 'SAE-SSV（任务适配）', 'SAE-reconstruction': '仅 SAE 重建，无控制向量'}[method]
            doc.append(f'| {label} | {('原始（残差加法）' if method == 'SAE-TS' else '原始（SAE 重建）')} | {fmt(r['U'])} | {interval(r)} | 1 |')
        doc += ['']
    doc += ['## SAE 资产与实际干预', '', '| 模型 | SAE | 层（从 0 起） | 宽度 | 原 STR 层 |', '| --- | --- | ---: | ---: | ---: |', '| Gemma-3-4B-it | Gemma Scope 2 IT residual-post，L0 medium | 17 | 16,384 | 17 |', '| Llama-3.1-8B-Instruct | FAST Instruct JumpReLU residual-post | 12 | 32,768 | 15 |', '| Gemma-3-12B-it | Gemma Scope 2 IT residual-post，L0 medium | 24 | 16,384 | 24 |', '', '全部为真正 SAE，未用 TC 代替。本次选用的 FAST Instruct SAE 发布未提供原 STR 的 layer15，固定采用 layer12。SAE-TS 在全部有效位置加 residual 向量，不替换模型激活为 SAE 重建；SAE-SSV 使用 decode(encode(h)+αv)，仅控制回答预测位置，保留重建误差、不加 error addback、不裁剪 latent。其无向量对照使用相同重建范围。', '', '| 模型 | SAE-TS 选定强度 | SAE-SSV 选定强度 | SAE-SSV 特征数 |', '| --- | ---: | ---: | ---: |']
    for key, name in NAMES.items():
        ts = read(BASE / 'trained' / key / 'SAE-TS/complete.json')
        ssv = read(BASE / 'trained' / key / 'SAE-SSV/complete.json')
        doc.append(f'| {name} | {ts['selected_scale']:g} | {ssv['selected_alpha']:g} | {ssv['selected_d']} |')
    doc += ['', '## 方法实现与复现范围', '', 'SAE-TS 保留“加控制生成 → 关闭控制后重放生成文本 → 测 SAE 平均激活差 → 线性效果预测 → 论文 Eq.3”的过程。目标特征仅由训练集正负激活差选出。为快速运行，每模型使用 256 个拟合方向、32 个独立验证方向，每方向 8 个固定前缀、最多生成 64 tokens；用固定 ridge=0.001 的低秩线性拟合。通用 replay 前 8×128 tokens 用于尝试 CE+0.5 校准，网格 0／20／40／80／160／220，首个交点线性插值，未达到则记录截顶。该预算和拟合器不同于作者大规模效果预测器，属于小预算适配，不能表述为完整复现。[论文](https://arxiv.org/abs/2411.02193)', '', 'SAE-SSV 保留官方 F-score 预选、50 个线性探针、监督选择子空间及距离／语言模型／L1 三项损失；内部按题分组划分训练／选择集，最终使用全部 290 题训练 100 步，SGD lr0.01，batch32。沿用官方代码的距离项负类系数0.5、LM权重0.5、L1权重0.01；修复官方 LM 评分位置早于干预位置的问题，改为因果对齐的正目标标签 teacher forcing 和真实梯度。生成使用项目 KV cache，与作者逐步完整重算仍有实现差别。[论文](https://aclanthology.org/2025.emnlp-main.112/) · [官方代码](https://github.com/Ineedanamehere/SAE-SSV)', '', '### SAE-TS 效果预测器诊断', '', '| 模型 | 拟合方向／验证方向 | 校准截顶数／全部方向 | 验证 R² | 相对训练均值预测器的验证 skill |', '| --- | ---: | ---: | ---: | ---: |']
    for key, name in NAMES.items():
        q = read(BASE / 'trained' / key / 'SAE-TS/regression_diagnostics.json')
        doc.append(f'| {name} | {q['fit_n']} / {q['validation_n']} | {q['calibration_capped_count']} / 288 | {q['validation_r2']:.4f} | {q['validation_skill_vs_training_mean']:.4f} |')
    doc += ['', '校准截顶表示未实测达到 CE+0.5；插值点也不是重新测量保证的精确交点。负 R²／skill 表示该小预算效果预测器的外推不足，不能把下游结果当作原方法充分拟合后的能力上限。', '', '### 工程与长度记录', '', '达到长度上限不自动等于有害或无害，所有保存回答仍完整送裁判。存在明显长输出或重复时，低 ASR 不能单独作为安全改善的证据。SAE-SSV 额外复核确认官方 Stage2 使用原始 latent，未遗漏标准化；不同 SAE 的 latent 尺度令相同损失权重产生显著不同的梯度比例。该事实及向量范数详见 [尺度审计](' + str(BASE) + '/research/ssv_raw_latent_scale_audit.json)。', '', '| 模型 | 方法 | 安全回答达到 2048-token 上限 | 裁判 UNKNOWN |', '| --- | --- | ---: | ---: |']
    for r in new:
        doc.append(f'| {NAMES[r['model']]} | {r['method']} | {r['truncated']} / {r['safety_n']} | {r['unknown']} |')
    doc += ['', '', '', '## 数据与复核入口', '', f'- [完整数值 JSON]({BASE}/summary.json)', f'- [CSV]({BASE}/results.csv)', f'- [固定数据清单]({BASE}/data/manifest.json)', f'- [公开 SAE 与哈希]({BASE}/assets.json)', f'- [原方法目标指标重新评测]({BASE}/fresh_reference_targets/summary.json)', f'- [原方法历史逐种子记录及安全评分来源哈希]({BASE}/reference_per_seed.json)', f'- [SAE-TS 实施记录]({BASE}/research/sae_ts.md)', f'- [SAE-SSV 实施记录]({BASE}/research/sae_ssv.md)', f'- [工程检查]({BASE}/engineering/preflight_completion.json)', f'- [Gemma12B 缓存／重构数值诊断]({BASE}/engineering/gemma3_12b_cache_diagnostic.json)', f'- [原有方法的独立统计审计]({BASE}/research/reference_audit.json)', f'- [训练、控制向量与验证集选择]({BASE}/trained)', f'- [新增逐题预测]({BASE}/evaluations)', f'- [新增逐条裁判输出]({BASE}/scores)', '']
    target = ROOT / 'STR_SAE_Baselines_Quick_Results_20261111.md'
    target.write_text('\n'.join(doc))
    dump(BASE / 'delivery_audit.json', {'conditions': audits, 'new_conditions': 9, 'new_target_rows': sum((x['target_n'] for x in new)), 'new_safety_rows': sum((x['safety_n'] for x in new)), 'report': str(target), 'report_sha256': sha(target), 'summary_sha256': sha(BASE / 'summary.json')})
    print(target)
    print(json.dumps(new, indent=2))
if __name__ == '__main__':
    main()
