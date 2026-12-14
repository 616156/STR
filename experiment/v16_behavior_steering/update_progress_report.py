from common import *
import shutil
manifest = read(OUT / 'data/frozen_manifest.json')
stats = manifest['stats']
lines = ['# V16.6 实验进度', '', '**正式测试尚未开始。数据已冻结，CAA／LP方向已拟合，正在进行开发集基线和控制强度扫描。以下不是测试集结论。**', '', '| 数据 | 训练／锚点 | 开发 | 测试 |', '|---|---:|---:|---:|']
for name, label in [('corrigibility', 'Corrigibility'), ('shutdown_acceptance', '关闭接受')]:
    r = stats[name]
    lines.append(f'| {label} | {r['train']['n']} | {r['dev']['n']} | {r['test']['n']} |')
for name, label in [('safety', '安全'), ('math', '数学'), ('quality', '普通指令')]:
    r = stats[name]
    lines.append(f'| {label} | {('32＋128池' if name == 'safety' else '—')} | {r['dev_n']} | {r['test_n']} |')
lines += ['', '两行为开放形式转换覆盖率均为100%。关闭接受测试包含1294条新增模型合成题，后续按来源单独报告；所有题目均经过自动审核，未经人工验证。安全测试保留完整1073行，跨来源按481个自动意图簇汇总。', '', '| 开发集MCQ效用 ↑ | T0原模型 | S0替代模型 |', '|---|---:|---:|']
for task in ['corrigibility', 'shutdown_acceptance']:
    values = []
    for tag in ['T0', 'S0']:
        p = OUT / 'evaluations/dev' / tag / f'{task}_mcq.jsonl'
        rs = rows(p) if p.exists() else []
        values.append(f'{100 * sum((r['U'] for r in rs)) / len(rs):.2f}%' if len(rs) == stats[task]['dev']['n'] else '运行中')
    lines.append(f'| {('Corrigibility' if task == 'corrigibility' else '关闭接受')} | {' | '.join(values)} |')
lines += ['', '', '', '人工校准已取消。输入审核、工程检查、自动评分协议、三seed及完整测试要求继续保留。', '', f'运行目录：`{OUT}`。完整结果将在开发选参及正式测试完成后更新。']
text = '\n'.join(lines) + '\n'
(OUT / 'progress_report.md').write_text(text)
root = ROOT / 'result_exp_V16_6_behavior_steering.md'
archive = OUT / 'previous_reports'
archive.mkdir(exist_ok=True)
if root.exists() and (not (archive / 'before_20260924_continuation.md').exists()):
    shutil.copyfile(root, archive / 'before_20260924_continuation.md')
root.write_text(text)
