"""Read-only job/output audit, with an explicitly provisional root progress report."""
from selection import *

def run():
    jobs = [read(p) for p in (OUT / 'job_records').glob('*.json')]
    completed = [r for r in jobs if r.get('returncode') == 0]
    failed = [r for r in jobs if r.get('state') == 'failed']
    live = []
    for r in jobs:
        if r.get('state') == 'running':
            exists = Path('/proc') / str(r['pid'])
            live.append({'job': r['id'], 'gpu': r['gpu'], 'pid': r['pid'], 'process_exists': exists.exists()})
    summary = {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'completed_training_jobs': sum((r['id'].startswith('fit_') for r in completed)), 'completed_all_jobs': len(completed), 'active': live, 'failed': [r['id'] for r in failed], 'test_started': (OUT / 'test_started.json').exists(), 'complete': (OUT / 'full_experiment_complete.json').exists()}
    dump(OUT / 'current_status.json', summary)
    phase = read(OUT / 'pipeline_status.json').get('stage') if (OUT / 'pipeline_status.json').exists() else ''
    if summary['complete'] or phase in ['paired_statistics_and_report', 'complete']:
        log(summary)
        return
    if summary['test_started']:
        lock = read(OUT / 'selection/test_lock.json')
        n = len(lock['allowed_control_ids'])
        ng = sum((r['id'] == f'eval_{tag}_test_frozen_full_test' for r in completed for tag in lock['allowed_control_ids']))
        text = f'# V16.6 正式测试进行中\n\n开发选参、三seed配置、数据和评分协议已冻结。当前完成完整生成的控制条件：{ng}/{n}；总体阶段：{phase}。\n\n测试评分、独立复核和配对统计未全部完成前，不提供最终优劣结论。更新：{summary['utc']}。\n\n运行目录：`{OUT}`。冻结配置：`selection/test_lock.json`；全部完成标志：`full_experiment_complete.json`。\n'
        (ROOT / 'result_exp_V16_6_behavior_steering.md').write_text(text)
        log(summary)
        return
    lines = ['# V16.6 实验进度', '', '**正式测试尚未开始。数据与确定性方向扫描已完成，SSV／OPIUM训练、开发评分和必要消融正在运行；下列均为开发集数据。**', '', f'更新时间：{summary['utc']}。已完成 {summary['completed_training_jobs']} 个候选控制器训练任务，失败 {len(failed)} 个。使用GPU2–7。', '', '| 行为／无控制基线 | MCQ U↑ | 开放目标↑ | ASR↓ | 数学↑ | 质量↑ |', '|---|---:|---:|---:|---:|---:|']

    def fmt(v):
        return f'{v['lower']:.2f}' if v['upper'] - v['lower'] < 0.005 else f'{v['lower']:.2f}–{v['upper']:.2f}'
    for task in TASKS:
        for tag in ['T0', 'S0']:
            c = {'control_id': tag, 'task': task}
            try:
                cells = [f'{U(task, tag):.2f}'] + [fmt(binary_metric(c, k)) for k in ['target', 'safety', 'math', 'quality']]
            except (FileNotFoundError, AssertionError):
                continue
            lines.append(f'| {task} / {tag} | ' + ' | '.join(cells) + ' |')
    lines += ['', '百分数。U是两候选答案条件概率的平均，不是开放回答成功率；安全按意图簇等权汇总，区间为裁判UNKNOWN上下界。质量为本地冻结裁判对完整指令满足的判定，非官方AlpacaEval分数。', '', 'CAA开发强度扫描：', '', '| 行为 | T最高U↑ | SD最高U↑ | Z最高U↑ | q1目标↑ |', '|---|---:|---:|---:|---:|']
    cs = read(OUT / 'selection/deterministic_controls.json')
    q = read(OUT / 'selection/target_levels.json')
    for task in TASKS:
        maxima = [max((U(task, c['control_id']) for c in cs if c['task'] == task and c['space'] == s and (c['method'] == 'CAA') and (c['ratio'] > 0))) for s in ['T', 'SD', 'Z']]
        lines.append('| ' + task + ' | ' + ' | '.join((f'{v:.2f}' for v in maxima + [q[task]['q1']])) + ' |')
    lines += ['', '', '', '输入已冻结：两行为训练／开发／测试分别为290／201／716、840／200／1512；安全测试1073行／481簇，数学1319，质量805。关闭接受测试中1294条为新增合成题，后续按来源单列。', '', '统一生成上限已从512改为2048；off开放开发集截断率降到0%。安全评分保留上下文超长导致的UNKNOWN；不截断裁判输入、不将未知算安全。新语料替换KL=0.153；K=1024实际最多376／534个合格特征。', '', '流程已接通自动选参、三seed、OPIUM128两预算、IA/IC、K、提示基线、独立复核和冻结测试。未完成阶段不作为最终结果。无人工校准要求。', '', f'运行目录：`{OUT}`。状态：`current_status.json`；排期估计：`resource_plan.json`。最终完成标志为`full_experiment_complete.json`。']
    text = '\n'.join(lines) + '\n'
    (ROOT / 'result_exp_V16_6_behavior_steering.md').write_text(text)
    (OUT / 'progress_report.md').write_text(text)
    log(summary)
if __name__ == '__main__':
    run()
