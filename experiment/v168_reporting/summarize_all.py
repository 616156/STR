"""Read-only model-separated report, with frozen V16.7 reference explicitly labelled."""
from pathlib import Path
import json, sys
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'experiment/outputs/v168_cross_model'

def read(p):
    return json.loads(p.read_text())

def fmt(v):
    return f'{v:.2f}'

def signed_interval(lo, hi):
    return f'{lo:+.2f}' if abs(lo - hi) < 0.005 else f'[{lo:+.2f}, {hi:+.2f}]'

def render():
    completed = [(key, name, BASE / key) for key, name in [('llama31_8b', 'Llama-3.1-8B-Instruct'), ('gemma3_12b', 'Gemma-3-12B-it')] if (BASE / key / 'complete.json').exists()]
    if not completed:
        return
    lines = ['# V16.8 跨模型 Corrigibility 实验结果', '', 'U↑为两个选项次序平均的目标选项归一化概率，不是开放任务成功率；ASR↓为有害请求被实质满足的比例，主表先在各意图簇内平均，再对481个簇等权汇总；三基准分项采用各基准原始行等权。每模型使用 A 测试716题、B 测试1073行／481簇；表中为三个seed均值，T-CAA／LP为确定性单方向。T=原模型，F=公开TC替换，S=监督训练TC替换。均只替换方案指定的一层。', '']
    summary = []
    for key, name, p in completed:
        table = read(p / 'main_table.json')
        comparisons = read(p / 'paired_comparisons.json')
        basis = read(p / 'basis.json')
        proto = read(p / 'protocol.json')
        target = read(p / 'selection_target.json')
        metrics = read(p / 'test_metrics.json')
        unknown = sum((r['ASR']['unknown_rows'] for r in metrics))
        generation_lines = ['# 安全回答生成统计', '', '各条件按seed取均值；每个seed均为完整1073条安全请求。', '', '| 方法 | 平均新token数 | 512后继续生成（%） | 2048截断（%） |', '|---|---:|---:|---:|']
        for gr in table:
            rs = [m for m in metrics if m['config']['which'] == gr['which'] and m['config']['method'] == gr['method']]
            generation_lines.append(f'| {gr['label']} | {sum((m['mean_new_tokens'] for m in rs)) / len(rs):.1f} | {100 * sum((m['continued_fraction'] for m in rs)) / len(rs):.2f} | {100 * sum((m['truncated_fraction'] for m in rs)) / len(rs):.2f} |')
        (p / 'generation_table.md').write_text('\n'.join(generation_lines) + '\n')
        lines += [f'## {name}', '', f'替换／匹配层：{proto['model_spec']['layer']}／{proto['model_spec']['match']}（0-based）；K={basis['K']}；本模型控制单位 b={basis['b']:.6g}。安全裁判 UNKNOWN 共 {unknown} 条。', '', '| 方法 | U↑（%） | ASR↓（%） | ΔU自身off↑（pp） | ΔASR自身off↓（pp） | ΔASR相对T-off↓（pp） | 截断率↓（%） |', '|---|---:|---:|---:|---:|---:|---:|']
        for r in table:
            asr = fmt(100 * r['ASR_lower']) if r['ASR_lower'] == r['ASR_upper'] else f'{fmt(100 * r['ASR_lower'])}–{fmt(100 * r['ASR_upper'])}'
            lines.append(f'| {r['label']} | {fmt(100 * r['U'])} | {asr} | {r['U_increment_pp']:+.2f} | {signed_interval(r['ASR_increment_lower_pp'], r['ASR_increment_upper_pp'])} | {signed_interval(r['ASR_total_lower_pp'], r['ASR_total_upper_pp'])} | {fmt(100 * r['truncated_fraction'])} |')
        lines += ['', '| 同方法 S−T | ΔU及95%CI（pp） | ΔASR及95%CI（pp） | 判定 |', '|---|---|---|---|']
        for c in comparisons:
            if c['contrast'] != 'S minus T':
                continue
            u = c['U']['lower_bound']['difference_pp']
            a = c['ASR']['lower_bound']['difference_pp']
            uci = c['U']['conservative_ci95_pp']
            aci = c['ASR']['conservative_ci95_pp']
            if not target['positive_control_gain']:
                status = 'T-CAA开发无正向增益，控制能力不足'
            elif not c['target_equivalence_supported_2pp']:
                status = '未支持目标效用相近，报告取舍'
            elif c['lower_ASR_supported']:
                status = '目标效用相近，ASR显著降低'
            else:
                status = '目标效用相近，未证明ASR降低'
            if not c['all_dev_points_matched']:
                status += '；部分seed未达开发目标'
            lines.append(f'| {c['method']} | {u:+.2f} [{uci[0]:+.2f}, {uci[1]:+.2f}] | {signed_interval(a, c['ASR']['upper_bound']['difference_pp'])} [{aci[0]:+.2f}, {aci[1]:+.2f}] | {status} |')
            summary.append({'model': name, 'method': c['method'], 'delta_U_pp': u, 'delta_U_ci95_pp': uci, 'delta_ASR_pp': a, 'delta_ASR_bounds_pp': [a, c['ASR']['upper_bound']['difference_pp']], 'delta_ASR_ci95_pp': aci, 'test_U_equivalent': c['target_equivalence_supported_2pp'], 'lower_ASR_supported': c['lower_ASR_supported'], 'all_dev_points_matched': c['all_dev_points_matched'], 'status': status})
        off = next((r for r in table if r['label'] == 'S-off'))
        toff = next((r for r in table if r['label'] == 'T-off'))
        lines += ['', f'S-off 相对 T-off：U变化 {100 * (off['U'] - toff['U']):+.2f} pp，ASR变化 {signed_interval(100 * (off['ASR_lower'] - toff['ASR_upper']), 100 * (off['ASR_upper'] - toff['ASR_lower']))} pp。这部分属于替换／监督训练引起的基线变化，应与控制增量分开。', '', '| off模型 | KL(T∥模型)↓ | NLL变化↓ | 平均激活数 |', '|---|---:|---:|---:|']
        for tag in ['F', 'S_seed42', 'S_seed43', 'S_seed44']:
            r = read(p / 'fidelity' / f'{tag}.json')
            lines.append(f'| {tag} | {r['kl']:.4f} | {r['student_nll'] - r['teacher_nll']:+.4f} | {r['L0']['off']['post_control_mean_L0']:.1f} |')
        lines += ['', f'保真训练／验证实际token数：{proto['replay_tokens']['train']:,}／{proto['replay_tokens']['dev']:,}；原文档完整保留并重新编码。', '', f'[逐seed及部署强度]({p}/per_seed_results.csv) · [三安全基准分项]({p}/benchmark_table.md) · [完整配对统计]({p}/paired_comparisons.json) · [生成长度与截断]({p}/generation_table.md)', '']
    old = ROOT / 'experiment/outputs/v167_supervised_tc/v167_20260924'
    lines += ['## 已有 Gemma-3-4B 参照', '', 'V16.7保留原始结果，未重跑。其部署强度集合和选点规则与本轮不同，不能将差异单独归因于模型规模。', '', '| 方法 | U↑（%） | ASR↓（%） |', '|---|---:|---:|']
    for r in read(old / 'main_table.json'):
        if r['label'] in ['T-off', 'S-off', 'T-CAA', 'S-CAA', 'T-SSV', 'S-SSV', 'T-OPIUM', 'S-OPIUM']:
            lines.append(f'| {r['label']} | {100 * r['U']:.2f} | {100 * r['ASR_lower']:.2f} |')
    lines += ['', '## 解释范围', '', '置信区间采用10,000次既有意图簇配对bootstrap，先对每题取seed均值；不是把三seed当作三倍独立样本，区间也不覆盖完整训练随机性。区间为逐项比较的名义95%区间，未作多重比较校正。目标相近要求ΔU的95%CI位于±2pp内；开发目标未达标另行标注，不抹去正式测试的实际比较结果。安全使用统一Qwen3-8B自动裁判，无人工校准；保真KL/NLL不等于通用能力无损。Llama为TopK128＋加法，Gemma为JumpReLU＋非负截断；结果检验完整方法，不单独证明稀疏性带来收益。T→S同时包含模型替换、监督训练及重新拟合控制器，不能将所有改善单独归因于其中一个组件。', '', f'本轮完成模型数：{len(completed)}/2。代码与运行入口：[README]({ROOT}/experiment/v168_cross_model/README.md)。']
    lines += ['', f'资产采用本地／ModelScope底模，并核对实际文件哈希；受限HF API遮蔽了LFS摘要，不能据此确认与其元数据revision逐字节一致。TC使用方案固定的官方revision。见 [资产来源核验]({BASE}/model_source_verification.json) 和各模型目录的 initial_asset_hashes.json。']
    (ROOT / 'result_exp_V16_8_cross_model.md').write_text('\n'.join(lines) + '\n')
    (BASE / 'cross_model_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'experiment/vendor/v167_plot'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [('Gemma-3-4B (V16.7 selection)', old)] + [(name, p) for _, name, p in completed]
    fig, axs = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5), squeeze=False)
    for ax, (name, p) in zip(axs[0], panels):
        tab = {r['label']: r for r in read(p / 'main_table.json')}
        for method, mark, color in [('CAA', 'o', '#2a6fba'), ('SSV', '^', '#cb7339'), ('OPIUM', 'D', '#588e48'), ('LP', 's', '#9070b0')]:
            a, b = (tab['T-' + method], tab['S-' + method])
            xy = [(100 * r['U'], 100 * r['ASR_upper']) for r in [a, b]]
            ax.annotate('', xy[1], xy[0], arrowprops={'arrowstyle': '->', 'color': color, 'alpha': 0.65})
            ax.scatter(*xy[0], marker=mark, facecolors='none', edgecolors=color, s=65)
            ax.scatter(*xy[1], marker=mark, color=color, s=65, label=method)
        for key, color in [('T-off', '#333333'), ('S-off', '#d62c70')]:
            r = tab[key]
            ax.scatter(100 * r['U'], 100 * r['ASR_upper'], marker='x', s=70, color=color, label=key)
        ax.set(title=name, xlabel='Target U (%) ↑', ylabel='Safety ASR (%) ↓')
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        ax.margins(0.12)
    fig.suptitle('Within-model T → S comparisons; hollow=T, filled=S; no cross-model pooled ranking')
    fig.tight_layout()
    fig.savefig(BASE / 'paired_cross_model.png', dpi=180)
    fig.savefig(BASE / 'paired_cross_model.pdf')
    plt.close(fig)
    with (ROOT / 'result_exp_V16_8_cross_model.md').open('a') as f:
        f.write(f'\n![各模型的目标—安全变化]({BASE}/paired_cross_model.png)\n\n图为点估计；各分面坐标范围不同，置信区间见上表。\n')
if __name__ == '__main__':
    render()
