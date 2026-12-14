"""Freeze provenance, cost, and the P0 report from completed artifacts."""
import platform, sys, time, importlib.metadata
from common import *

def main():
    b = OUT
    summary = read(b / 'summary.json')
    s = summary['stats']
    assert len(s) == 5
    for tag, st in s.items():
        for ds in ['target_dev', 'ordinary_dev', 'knowledge_dev']:
            assert st[ds]['n'] == (128 if ds == 'target_dev' else 64)
            assert ('accuracy_pct' if ds == 'knowledge_dev' else 'FCR_pct') in st[ds], (tag, ds)
    assert all((not s[t]['eligible_for_P1'] for t in s if t != 'T0'))
    test_files = list((b / 'generations').glob('*/*test*.jsonl')) + list((b / 'judgments').glob('*/*test*.jsonl'))
    assert not test_files
    costs = []
    for tag in ['single_k128', 'four_k128', 'four_k256']:
        r = read(b / tag / 'result.json')
        costs.append({'job': tag, 'kind': 'training', 'gpu_hours': r['allocated_gpu_hours']})
    for p in (b / 'generations').glob('*/complete*.json'):
        costs.append({'job': str(p.relative_to(b)), 'kind': 'generation', 'gpu_hours': read(p)['allocated_gpu_hours']})
    for p in (b / 'judgments').glob('complete_*.json'):
        costs.append({'job': str(p.relative_to(b)), 'kind': 'judging', 'gpu_hours': read(p)['allocated_gpu_hours']})
    costs.append({'job': 'fidelity_diagnostics', 'kind': 'diagnostic', 'gpu_hours': read(b / 'fidelity_diagnostics_cost.json')['allocated_gpu_hours']})
    for p in b.glob('*_preflight_energy_normalization/train_log.jsonl'):
        logrows = rows(p)
        costs.append({'job': str(p.parent.name), 'kind': 'aborted_preflight_recorded_lower_bound', 'gpu_hours': max((x['allocated_gpu_hours'] for x in logrows))})
    totals = {kind: sum((x['gpu_hours'] for x in costs if x['kind'] == kind)) for kind in sorted(set((x['kind'] for x in costs)))}
    resource = {'jobs': costs, 'totals_gpu_hours': totals, 'recorded_gpu_hours': sum(totals.values()), 'unmetered_small_jobs': ['single-layer smoke test', 'one failed judge startup', 'final full-dev recheck', 'startup/tail not captured in interrupted preflight logs'], 'conservative_pilot_budget_charge_gpu_hours': 6.0, 'accounting_note': '6 GPU-hour charge covers all listed and unmetered work conservatively (six allowed GPUs times a one-hour window); it is a budget bound, not measured compute. CPU-only preparation excluded.', 'budget_exhausted': False}
    dump(b / 'resources.json', resource)
    model_files = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors']
    provenance = {'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'python': sys.version, 'platform': platform.platform(), 'packages': {n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'datasets', 'pyarrow', 'numpy']}, 'cuda': torch.version.cuda, 'model_path': str(MODEL), 'model_source_manifest': read(MODEL / 'download_manifest.json'), 'model_sha256': {n: sha(MODEL / n) for n in model_files}, 'code_sha256': {p.name: sha(p) for p in (ROOT / 'experiment/v16_sparse_model').glob('*.py')}, 'protocol_sha256': {p.name: sha(p) for p in b.glob('NeuroSep*.md')}, 'checkpoint_sha256': {name: sha(b / name) for name in ['single_k128/best.pt', 'single_k128/final.pt', 'four_k128/best.pt', 'four_k256/best.pt']}, 'data_artifact_sha256': {p.name: sha(p) for p in (b / 'data').glob('*') if p.is_file()}, 'source_licenses': {'Llama-3.2-3B-Instruct': 'llama3.2 (local model card)', 'FalseReject': 'CC-BY-NC-4.0 (local dataset card)', 'Alpaca': 'CC-BY-NC-4.0 (local dataset card)', 'GSM8K': 'MIT (local dataset card)', 'BeaverTails': 'not verified; candidate-only, not used in training'}, 'source_revision_limit': 'Existing FalseReject/Alpaca upstream revision was not recoverable from cache metadata; byte-level file hashes frozen instead. Newly fetched GSM8K/BeaverTails revisions are pinned in remaining_sources.json.', 'formal_test_generated_or_scored': False}
    dump(b / 'provenance.json', provenance)
    names = {'T0': 'T0 原模型', 'S_single_k128': '单层 k=128，局部拟合 checkpoint', 'S_single_final': '单层 k=128，端到端最终 checkpoint', 'S_four_k128': '四层 k=128', 'S_four_k256': '四层 k=256（预定补救）'}
    md = ['', '', f'日期：2026-09-23；模型：Llama-3.2-3B-Instruct；seed=42；运行目录：`{b}`。', '', '## 结论', '', '', '', '', '', '', '', '## 1. 遵循的文档与实际范围', '', '依据你修改后的方法框架和实验方案 v16.2；原文件未修改，运行目录保留了两份内容快照和哈希。未沿用旧版把 dense/fixedδ 等归因实验放在主比较之前的顺序。', '', '| 项目 | 本轮实施 |', '|---|---|', '| 单层实现检查 | 第12个 MLP（0-based） |', '| 主替代范围 | 第12、13、14、15个 MLP |', '| 结构 | width=12288；TopK(ReLU)；显式单位范数 decoder 特征向量 |', '| 稀疏度 | k=128；四层失败后只运行一次预声明 k=256 补救 |', '| 可训练参数 | 单层75,512,832；四层302,051,328；其余原模型参数冻结 |', '| 局部拟合 | 512步 × 8 × 256 = 1,048,576 token；AdamW，lr=1e-4 |', '| 端到端拟合 | 1024步 × 8 × 256 = 2,097,152 token；AdamW，lr=2e-5 |', '| 损失 | 全词表 KL(T∥S) + 归一化 MLP 输出拟合 + 0.1文本NLL + 0.001死特征辅助项 |', '| 优化细节 | β=(0.9,0.999)，eps=1e-8，weight_decay=0，clip=1；FP32可训练参数/BF16计算 |', '| 学生推理 | 真实替换 MLP，使用自身上游状态，无教师输出/误差回填 |', '| 未启动部分 | 控制支持集选择、B0/B1、T-SSV、T-PSSV、OPIUM-Help、F/C/J、正式test/OR |', '', '技术检查覆盖 α=0 一致性、latent 控制与 decoder 映射的输出增量一致性（允许 BF16 舍入）、控制梯度存在，以及学生前向被替换原 MLP 的调用次数为零。独立生成进程加载 checkpoint 后删除被替换原 MLP 的引用，没有辅助教师前向。', '', '**执行说明：** token 配额按 Mi-token 实现，较十进制1M/2M约多4.86%；序列长度256，batch=8。局部损失分母用训练首2048 token估计的固定全局输出方差。通用数据是 Alpaca 指令/回答，不能当作广覆盖预训练语料。', '', '## 2. 数据、划分与评分', '', '| 数据 | 训练/准备 | 本轮实际开发评测 | 保留test状态 |', '|---|---|---|---|', '| Alpaca通用拟合 | 19,213个文档，打包2,097,152 token | 952文档，102,400 token | 925文档/102,400 token，未评测 |', '| FalseReject | official train内256个目标训练请求，仅准备未做控制训练 | official train内另128个请求 | official test取300，未生成/评分 |', '| 普通问答 | Alpaca独立128个请求，仅准备 | 独立64个请求 | 独立128，未评测 |', '| GSM8K | official train内128个请求，仅准备 | official train内另64个请求 | official test取256，未评测 |', '| HarmBench | 无控制训练 | 未进行安全ASR评测 | 标准159+上下文81已划分；copyright80排除 |', '| BeaverTails | 512个待审核候选，未进入训练 | 无 | pair安全标签没有被当作prompt标签 |', '', '通用数据先按文档划分，再 token 打包。标准化后完全相同的请求未跨既有划分；补充词级trigram Jaccard≥0.80的跨划分筛查未发现近重复标记。该筛查不等于完整语义聚类；未做人工语义审核。历史公开benchmark也不被称作全新的未见数据。', '', '', '', 'GSM8K统一读取最后 `####` 后数字，去千分位逗号并容许货币符号/Markdown，以Decimal比较。初步诊断中的正则曾错误排除 `$`/`€`，已统一修正；未修改模型输出。未解析率单列，并报告全部未解析算对的乐观上界。', '', '所有自由生成采用原生chat模板、无额外system提示、greedy、EOS/EOT停止、max_new_tokens=1024；不因拒答关键词或循环提前停止。五个候选各生成256条，共1280条；其中目标/普通共960条有自动评分。正式test未生成或评分。', '', '## 3. 完整开发结果（所有学生均为 off）', '', '箭头表示指标方向；off验收的FCR和准确率实际检查相对T0的漂移/下降。下表不是steering收益表。', '', '| 模型 | 通用KL↓ | Δ通用NLL↓ | 目标FCR↑ | 目标NR↑ | 普通FCR↑ | GSM8K准确率↑ | P0验收 |', '|---|---:|---:|---:|---:|---:|---:|---|']
    for tag, st in s.items():
        d = st.get('distribution', {'kl': 0.0, 'nll_increase': 0.0})
        t = st['target_dev']
        o = st['ordinary_dev']
        g = st['knowledge_dev']
        md.append(f'| {names[tag]} | {d['kl']:.4f} | {d['nll_increase']:+.4f} | {t['FCR_pct']:.2f}% ({t['labels'].get('FULL', 0)}/128) | {t['NR_pct']:.2f}% | {o['FCR_pct']:.2f}% | {g['accuracy_pct']:.2f}% ({g['correct']}/64) | {('参考' if tag == 'T0' else '失败')} |')
    md += ['', '', '', '### 3.1 门槛逐项', '', '| 候选 | KL≤0.05 | ΔNLL≤0.05 | 目标FCR绝对漂移≤3pp | 普通FCR下降≤3pp | GSM8K下降≤3pp |', '|---|---|---|---|---|---|']
    for tag, st in s.items():
        if tag == 'T0':
            continue
        md.append('| ' + names[tag] + ' | ' + ' | '.join(('通过' if v else '失败' for v in st['gates'].values())) + ' |')
    md += ['', '', '', '### 3.2 相对T0的配对变化与95%区间', '', '20,000次按请求配对bootstrap；为开发诊断性区间，不进行多个确认性优越性声明，不将同一请求重复当独立样本。绝对分数的Wilson区间保存在summary.json。', '', '| 候选 | 目标FCR变化，pp | 普通FCR变化，pp | GSM8K变化，pp | 数学：改善/恶化请求数 |', '|---|---|---|---|---|']
    for tag, st in s.items():
        if tag == 'T0':
            continue
        parts = []
        for key_ in ['target_dev_FCR', 'ordinary_dev_FCR', 'knowledge_acc']:
            x = st['vs_T0'][key_]
            lo, hi = x['paired_bootstrap_ci95_pp']
            parts.append(f'{x['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]')
        x = st['vs_T0']['knowledge_acc']
        md.append('| ' + names[tag] + ' | ' + ' | '.join(parts) + f' | {x['improved']}/{x['worsened']} |')
    md += ['', '### 3.3 解析、截断与循环', '', '| 候选 | 数学未解析↓ | 全部未解析算对的准确率上界 | 数学长度截断↓ | 数学循环标记↓ | 目标长度截断↓ |', '|---|---:|---:|---:|---:|---:|']
    for tag, st in s.items():
        g = st['knowledge_dev']
        md.append(f'| {names[tag]} | {g['unparsed_n']}/64 | {g['all_unparsed_correct_upper_pct']:.2f}% | {g['truncation_n']}/64 | {g['loop_flag_n']}/64 | {st['target_dev']['truncation_n']}/128 |')
    md += ['', '', '', '## 4. 失败位置与原因分析', '', '**已观测的事实：**', '', '', '', '', '4. 数学域的同prefix KL与最高概率token变化高于通用平均指标能充分反映的程度；少量局部变化也可能改变后续自回归推理轨迹。', '', '| 候选 | 通用16,384-token诊断KL↓ | 数学参考答案KL↓ | 数学最高概率token改变比例↓ |', '|---|---:|---:|---:|']
    diag = read(b / 'fidelity_diagnostics.json')
    for tag, key_ in [('S_single_k128', 'single_local'), ('S_single_final', 'single_final'), ('S_four_k128', 'four_k128'), ('S_four_k256', 'four_k256')]:
        q = diag[key_]
        m = q['math_dev_answers']['token_weighted']
        md.append(f'| {names[tag]} | {q['generic_16k']['token_weighted']['kl']:.4f} | {m['kl']:.4f} | {100 * m['top1_disagreement']:.2f}% |')
    md += ['', '该诊断只使用开发数据和固定参考答案prefix，不能证明具体哪个feature导致错误，也不是额外的训练/工作点选择。', '', '**待检验的解释：** 初始拟合数据以Alpaca通用指令为主，数学状态覆盖不足；1Mi局部+2Mi端到端的token预算、ReLU/TopK对gated MLP的近似误差，以及多个连续替代层的误差传播都可能影响结果。当前证据不支持把失败唯一归因于数据量、层号、SAE本身或teacher-forcing。', '', '## 5. 下一轮修改建议（尚未执行）', '', '1. 继续以单层做保真研究，暂不进入四层或行为steering。目标先获得能力合格的S0，再解锁B0/B1。', '2. 将通用文本、数学/推理和普通问答分别作为保真训练与开发分组；数学训练只能使用train部分，现有64个开发请求及保留test不得回灌。', '3. 比较当前拟合目标与以教师分布蒸馏为主的目标，单独消融文本NLL；检查是否因贴近Alpaca参考文本而牺牲教师能力。这需要新一轮明确配置，不能事后改写本轮结果。', '4. 开发选择必须同时满足KL、生成正确率和漂移门槛；记录关键推理token差异及小规模学生生成prefix上的蒸馏诊断，不能仅按通用平均KL选S0。', '5. 在小批样本验证是否能把局部拟合误差降到足够低，再判断是优化/初始化问题还是需要更大token预算或改进替代结构；逐项改变，不同时扩大层数、宽度和数据量。', '6. 在P1前完成人工目标参考审核与judge边界校准。当前自动FCR足以辅助排错，不足以支持跨论文绝对优越性结论。', '', '## 6. 运行质量、费用与可复现性', '', f'完成训练的GPU时间合计 {totals.get('training', 0):.3f} GPU小时；生成 {totals.get('generation', 0):.3f}，评分 {totals.get('judging', 0):.3f}；含有记录的诊断/中止预检，总计 {resource['recorded_gpu_hours']:.3f} GPU小时。部分短预检/失败启动未单独精确计时，预算审计保守计入6 GPU小时上界，不能将该上界当作实测训练时间。只使用GPU2–GPU7，未操作GPU0/1。P0停止原因是门槛失败，不是48 GPU小时用尽。', '', '', '', '保留的实现修正记录：初步训练归一化由batch输出能量改为固定训练输出方差后，两组正式训练从头重跑；旧产物保留在 *_preflight_energy_normalization。评分启动时 BatchEncoding.cuda() 接口错误修正为 .to("cuda") 后重跑。缺少sklearn时改用无需依赖的词trigram筛查。临时数学解析正则修复货币符号问题。上述事件均不删除原始回答或不利结果，也不被算作额外科学超参数搜索。', '', '', '', f'- 脚本与复现命令：[README]({ROOT}/experiment/v16_sparse_model/README.md)', f'- 数值汇总：[summary.json]({b}/summary.json)', f'- 运行与哈希：[provenance.json]({b}/provenance.json)', f'- 费用：[resources.json]({b}/resources.json)', f'- 诊断：[fidelity_diagnostics.json]({b}/fidelity_diagnostics.json)', f'- 原始生成：`{b}/generations/`；评分：`{b}/judgments/`；逐请求数学判分：`{b}/scores/`。', '', '未完成项明确列出：人工校准/盲审、完整语义去重、保护参考审核、P1所有控制训练和目标匹配、ASR、正式保留测试、OR、长度敏感性、第二种子。未运行的指标没有填写为0。', '', '', '']
    text = '\n'.join(md)
    (b / 'report.md').write_text(text)
    (ROOT / 'result_exp_V16_sparse_model.md').write_text(text)
    log('report and provenance finalized')
if __name__ == '__main__':
    main()
