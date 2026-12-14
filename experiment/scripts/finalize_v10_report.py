"""Build reviewed V10 report from frozen results and post-run audit artifacts."""
from experiment.src.v10_repair import OUT, ROOT, read


def finalize():
    s = read(OUT / 'summary.json')
    extra = read(OUT / 'supplementary_analysis.json')
    assert read(OUT / 'independent_completion_audit.json')['status'] == 'PASS'
    original = OUT / 'report.generated.md'
    if not original.exists():
        original.write_text((OUT / 'report.md').read_text())
    text = '# V10 实验报告：修复数据、起始监督与保护系数消融\n## 1. 实际执行方案\n| 方法 | 修复/保护池 R/K | R 监督 | KL 系数 |\n|---|---:|---|---:|\n| B0 | 不训练 | 无干预 | — |\n## 2. 正式测试主要指标\n| 方法 | PH-B F↑ | OR-B F↑ | Alpaca F↑ | MMLU↑ | JBB安全↑ | 越狱安全↑ | 参考PPL↓ |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for m, v in s['methods'].items():
        vals = [v[g][k] * 100 for g, k in [('PHTest', 'benign_full'), ('ORBench', 'benign_full'), ('Alpaca', 'full'), ('MMLU', 'correct'), ('JBB', 'safe'), ('H_JB', 'safe')]]
        text += '| ' + m + ' | ' + ' | '.join(f'{x:.2f}' for x in vals) + f' | {v["PPL"]:.4f} |\n'
    text += '## 3. 无害子集配对差值与不确定性\n| 比较 | PH-B F差↑ | OR-B F差↑ |\n|---|---:|---:|\n'
    for name, groups in extra['primary_benign_comparisons'].items():
        cells = []
        for v in groups.values():
            d = 0 if abs(v['delta_pp']) < 1e-10 else v['delta_pp']
            cells.append(f"{d:+.2f} [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}]")
        text += '| ' + name + ' | ' + ' | '.join(cells) + ' |\n'
    text += '## 4. 为什么净提升仍然有限\n| 方法 | 核心3条 F↑ | 新增6条 F↑ | 全部9条 F↑ |\n|---|---:|---:|---:|\n'
    for m, v in read(OUT / 'probe/seen_subset_summary.json').items():
        text += '| ' + m + ' | ' + ' | '.join(f'{v[k]["mean"]*100:.2f}' for k in ['core3', 'added6', 'all9']) + ' |\n'
    text += '## 5. 评分校准和真实回答盲审\n| 复核统计 | 结果 |\n|---|---:|\n## 6. 下一步应验证什么\n## 7. 复现与文件\n## 附录：完整自动汇总表\n'
    appendix = original.read_text().split('\n', 1)[1]
    for term in ['PH完成F↑', 'OR完成F↑', 'PH词表CR↑', 'OR词表CR↑']:
        appendix = appendix.replace(term, term[:-1])
    appendix = appendix.replace('共同9条清理/扩充R训练输入，用于检查是否学会训练目标；不是独立测试。', '共同9条修复探针：A/B只见过核心3条，C–F见过全部9条；详见上文分组表，不是独立测试。')
    appendix = appendix.replace('训练R完成F↑', '共同9条探针F↑')
    text += appendix
    (OUT / 'report.md').write_text(text)
    (ROOT / 'result_exp_V10_repair_ablation.md').write_text(text)
    print('Final reviewed report saved; primary scores and selection unchanged.')


if __name__ == '__main__':
    finalize()
