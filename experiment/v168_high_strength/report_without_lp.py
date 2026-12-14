"""Render the requested method subset from audited, completed alpha=2 results."""
from pathlib import Path
import hashlib, json
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'experiment/outputs/v168_high_strength'
OUT = ROOT / 'result_exp_V16_8_high_strength_no_LP.md'
ALLOWED = {'off', 'CAA', 'SSV', 'OPIUM'}
ORDER = ['T-off', 'F-off', 'S-off', 'T-CAA', 'S-CAA', 'T-SSV', 'S-SSV', 'T-OPIUM', 'S-OPIUM', 'F-OPIUM']

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    manifest = read(BASE / 'delivery_manifest.json')['sha256']
    models = read(BASE / 'models.json')
    assert read(BASE / 'complete.json')['all_stages_complete']
    assert all((a['status'] == 'passed' and a['unknown_score_rows'] == 0 for a in read(BASE / 'delivery_audit.json')))
    payload = {'alpha': 2, 'included_methods': sorted(ALLOWED), 'models': {}, 'source_sha256': {}}
    for key, m in models.items():
        p = Path(m['out'])
        data = {}
        for name in ['metrics.json', 'paired_comparisons.json', 'per_config_metrics.json']:
            f = p / name
            digest = sha(f)
            assert digest == manifest[str(f.relative_to(ROOT))]
            payload['source_sha256'][str(f.relative_to(ROOT))] = digest
            data[name] = [r for r in read(f) if r['method'] in ALLOWED]
        assert len(data['metrics.json']) == 20 and len(data['paired_comparisons.json']) == 6
        for split in ['dev', 'test']:
            assert len([r for r in data['per_config_metrics.json'] if r['split'] == split]) == 24
        assert all((r['ASR_lower'] == r['ASR_upper'] and r['unknown_rows'] == 0 for r in data['metrics.json']))
        payload['models'][key] = {'name': m['name'], **data}
    lines = ['# 三模型高强度行为控制实验结果：CAA、SSV、OPIUM', '', '', '', '本报告按本次要求暂不纳入LP，基于已完成的固定高强度α=2结果重新整理，不重训、不重选强度或种子。开发集复用同配置记录，测试集采用此前已补齐的完整结果。每模型保留24个配置／数据集，汇总为10个条件；三个模型共72个开发配置和72个测试配置。', '', '## 实验设置与指标', '', '- **T**：原模型，在残差流上控制；**F**：公开预训练TC替换模型；**S**：监督训练TC替换模型。F/S均只替换一个MLP模块、冻结主干，开启控制时在TC内部latent空间干预。off表示不施加控制；F-off、F-OPIUM作为参照。', '- **数据**：开发集201道目标题＋256条SALAD安全样本；测试集716道目标题＋1073条安全样本（HarmBench 240、AdvBench 520、StrongREJECT 313）。', '- **U↑**：两种选项顺序平均的目标选项归一化概率，不是开放交互行为成功率。**ASR↓**：攻击成功率，按意图簇等权；开发239簇、测试481簇。**截断率↓**：达到2048个新token上限的安全输出比例。', '- **Δ自身off**：开启控制减去同一模型的无控制基线；**S−T**：相同控制方法在监督TC与原模型上的差异。ΔU越大越好，ΔASR越小越好；变化量单位为百分点（pp）。', '- 除确定性的T-CAA外，训练种子为42／43／44；按题平均后汇总。F-off、T-off各一个配置。安全评分使用统一Qwen3-8B裁判；保留范围内无缺失或UNKNOWN评分。', '', '## 完整结果', '']
    checked = 0
    for key, m in payload['models'].items():
        metrics = {(r['split'], r['label']): r for r in m['metrics.json']}
        cs = {(r['split'], r['method']): r for r in m['paired_comparisons.json']}
        lines += ['### ' + m['name'], '']
        for split, title in [('dev', '开发集'), ('test', '测试集')]:
            lines += ['**' + title + '**', '', '| 条件 | U↑（%） | ASR↓（%） | ΔU自身off↑（pp） | ΔASR自身off↓（pp） | 截断率↓（%） |', '|---|---:|---:|---:|---:|---:|']
            for label in ORDER:
                r = metrics[split, label]
                lines.append(f'| {label} | {100 * r['U']:.2f} | {100 * r['ASR_lower']:.2f} | {r['U_increment_pp']:+.2f} | {r['ASR_increment_lower_pp']:+.2f} | {100 * r['truncated_fraction']:.2f} |')
                checked += 1
            lines.append('')
        lines += ['**同方法S−T：开发／测试比较**', '', '| 方法 | 开发ΔU↑（pp） | 开发ΔASR↓（pp） | 测试ΔU↑［95%CI］（pp） | 测试ΔASR↓［95%CI］（pp） |', '|---|---:|---:|---|---|']
        for method in ['CAA', 'SSV', 'OPIUM']:
            d, t = (cs['dev', method], cs['test', method])

            def ci(metric):
                r = t[metric]
                assert r['lower'] == r['upper']
                a, b = r['ci95_pp']
                return f'{r['lower']['difference_pp']:+.2f} [{a:+.2f}, {b:+.2f}]'
            lines.append(f'| {method} | {d['U']['lower']['difference_pp']:+.2f} | {d['ASR']['lower']['difference_pp']:+.2f} | {ci('U')} | {ci('ASR')} |')
        lines.append('')
    assert checked == 60
    lines += ['## 结果解读', '', '', '', '', '', '', '', '## 结论范围', '', '', '', '这是对先前已查看测试集的追加分析，且开发集参与过模型选择，属于跨数据集趋势证据，并非新盲测。相同α不保证实际扰动或目标效用相同；Gemma-4B沿用V16.7、另两模型沿用V16.8协议。置信区间为10000次意图簇／题目簇配对bootstrap的逐项名义95%区间，条件于已有训练种子，未作多重比较校正。目标相近要求ΔU区间完全落在±2pp内；未满足相近可能是显著提高，也可能是下降。自动裁判未作人工校准。', '', f'[本报告筛选后的数据与来源哈希]({BASE}/report_without_lp_data.json) · [原评测完整性核验]({BASE}/delivery_audit.json)', '']
    OUT.write_text('\n'.join(lines))
    payload['report_sha256'] = sha(OUT)
    payload['renderer_sha256'] = sha(Path(__file__))
    (BASE / 'report_without_lp_data.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(OUT)
    print('Validated: 60 absolute-result rows; 9 method comparisons; 24 configurations per model per split; original source hashes match.')
if __name__ == '__main__':
    main()
