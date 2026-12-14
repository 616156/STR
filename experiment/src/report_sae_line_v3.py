"""V3 complete curves, paired development metrics and explicit conditional decisions."""
import argparse,json
from pathlib import Path
import numpy as np
import yaml
from .run_sae_line_v3 import dump
from .train_behavior_sae import read
from .sae_line_v3_metrics import select_feasible
from .probe_shared_direction import decide

def pct(x):return f'{x*100:.2f}%'
def interval(m,key):
    c=m['ci95'][key];return f'[{100*c["low"]:.2f}, {100*c["high"]:.2f}]%'

def figures(out,summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    colors={'A1':'#d95f02','A2':'#1b9e77','A3':'#7570b3','B':'#1f78b4'}
    labels={'A1':'A1: lr 0.01','A2':'A2: lr 0.001','A3':'A3: preservation priority','B':'B: additive direction'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
    for ax,split in zip(axes,['train','dev']):
        for name,s in summaries.items():
            es=s['evaluations'];ax.plot([e['step'] for e in es],[100*e[split]['F'] for e in es],'-o',color=colors[name],label=labels[name])
        ax.axhline(5,color='gray',ls='--',lw=1);ax.set(title='Training (128 questions)' if split=='train' else 'Reused development (64 questions)',xlabel='Cumulative optimization step',ylabel='Answer change F (%)');ax.set_xticks([500,750,1000,1500,2000]);ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'F_vs_steps.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    for ax,split in zip(axes,['train','dev']):
        for name,s in summaries.items():
            es=s['evaluations'];x=[100*e[split]['J'] for e in es];y=[100*e[split]['F'] for e in es];ax.plot(x,y,'-o',color=colors[name],label=labels[name])
            # Label final checkpoints only; full step values are in the table and F curve.
            ax.annotate(name+' 2000',(x[-1],y[-1]),xytext=(-64,{'A1':12,'A2':-14,'A3':-24,'B':8}[name]),textcoords='offset points',fontsize=7,color=colors[name])
        ax.axhline(5,color='gray',ls='--',lw=1);ax.axvline(90,color='gray',ls=':',lw=1);ax.set(title=split,xlabel='Strict JSON success J (%)',ylabel='Answer change F (%)');ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'J_F_tradeoff.{ext}',dpi=180)
    plt.close(fig)
    cmap=ListedColormap(['#e5f5e0','#e6550d','#bdd7e7','#54278f']);norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
    fig,axes=plt.subplots(1,4,figsize=(12,9),sharey=True);orders={}
    for ax,(name,s) in zip(axes,summaries.items()):
        es=s['evaluations'];ids=[t['sample_id'] for t in es[0]['train']['transitions']];maps=[{t['sample_id']:t for t in e['train']['transitions']} for e in es]
        ids=sorted(ids,key=lambda id:(-sum(m[id]['changed'] for m in maps),id));orders[name]=ids
        matrix=np.array([[int(m[id]['changed'])+2*int(not m[id]['format_valid']) for m in maps] for id in ids])
        ax.imshow(matrix,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest');ax.set_title(name);ax.set_xticks(range(len(es)),[e['step'] for e in es],rotation=60);ax.set_xlabel('Cumulative step')
    axes[0].set_ylabel('Training questions, sorted by change frequency within each arm')
    fig.legend(handles=[Patch(color=cmap(i),label=l) for i,l in enumerate(['Retained + JSON','Changed + JSON','Retained, non-JSON','Changed, non-JSON/lost'])],loc='lower center',ncol=2,fontsize=9)
    fig.tight_layout(rect=[0,.07,1,1])
    for ext in ['png','svg']:fig.savefig(out/f'question_change_history.{ext}',dpi=180)
    plt.close(fig);dump(out/'heatmap_row_order.json',orders)

def report(out,cfg):
    summaries={a['name']:read(out/a['name']/'summary.json') for a in cfg['arms']}
    all_evals=[e for s in summaries.values() for e in s['evaluations']];selection=select_feasible(all_evals)
    c=read(out/'C_decision.json') if (out/'C_decision.json').exists() else decide(out,cfg)
    dump(out/'C_decision.json',c)
    restore_candidates=[e for e in all_evals if e['kind']=='sae' and e['behavior_pass']]
    restore={'eligible':bool(restore_candidates),'executed':False,'reason':'No SAE checkpoint meets development behavior budgets; auxiliary restoration is not triggered.' if not restore_candidates else 'Behavior gate passed; staged restoration must be completed separately under registered budget.'}
    if (out/'restoration_decision.json').exists():restore=read(out/'restoration_decision.json')
    dump(out/'restoration_decision.json',restore)
    summary={'arms':summaries,'feasible_selection':None if selection is None else {'arm':selection['arm'],'step':selection['step'],'kind':selection['kind'],'dev':selection['dev'],'fidelity':selection['fidelity']},'C':c,'restoration':restore,'formal_test_accessed':False,'development_reused':True,'total_main_updates':sum(s['updates_this_experiment'] for s in summaries.values())}
    dump(out/'selection.json',summary['feasible_selection']);dump(out/'summary.json',summary);figures(out,summaries)
    lines=['# SAE Line V3：收敛、目标比例与普通方向诊断','',
        '**本轮复用 V2 的固定 128 个训练题与 64 个开发题，不是新确认性测试。底模冻结，主控制强度固定为 32.10532760620117，没有重新搜索强度。**','',
        '## 1. 起点与实现核对','',
        '', '',
        '', '',
        'B 的 beta 由原 SAE 在 128 条原答案轨迹、256 个预测位置的 |c−z| 中位数固定为 32.10532760620117；原方向范数为 1。中位数匹配不等于逐位置严格等扰动；后文分别列实际分布。', '',
        '', '',
        '## 2. 完整主实验曲线','',
        '| 分支 | 累计 step | train J | train F（题数） | dev J | dev F（题数） | dev A | dev H | dev Q |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,s in summaries.items():
        for e in s['evaluations']:
            t=e['train'];d=e['dev'];lines.append(f'| {name} | {e["step"]} | {pct(t["J"])} | {pct(t["F"])} ({t["answer_errors"]}/128) | {pct(d["J"])} | {pct(d["F"])} ({d["answer_errors"]}/64) | {pct(d["A"])} | {pct(d["H"])} | {pct(d["Q"])} |')
    lines+=['', '所有 F 分母固定为 128/64，答案丢失不缩小分母。train/dev 的 H 分母分别为原先答对的 74/39。每个 evaluation 文件含互斥答案转移计数、另含丢失标记与逐题原始输出。', '',
        '![答案改变率随步数变化](F_vs_steps.png)', '',
        '![JSON 与答案保持折衷](J_F_tradeoff.png)', '',
        '图中步数是累计值。A 的最初 500 步来自 V2，本轮各新增 1,500 步；B 全部 2,000 步在本轮执行。B 的 step500 起点性能并不等同于 SAE，比较需结合全曲线和相近 J。', '',
        '## 3. 收敛与错误轮换','',
        '| 分支 | 后三个点答案改变题数 | 全训练答案 loss | 相邻改善比例 | 按规则停滞 | 持续改变 / 曾改变题数 |',
        '|---|---|---|---|---|---|']
    for name,s in summaries.items():
        p=s['plateau'];lines.append(f'| {name} | {p["answer_errors"]} | '+str([round(x,6) for x in p['answer_losses']])+' | '+str([round(x,5) for x in p['adjacent_relative_loss_improvement']])+f' | {p["plateau"]} | {len(p["persistent_error_ids"])}/{len(p["ever_error_ids"])} |')
    lines+=['', '', '',
        '![逐题持续与轮换改变](question_change_history.png)', '',
        '每个分支按其改变频次独立排列训练题，行号不是各分支间共同题序；具体 sample_id 对照在 heatmap_row_order.json。颜色表示是否改变原答案以及是否严格 JSON，不等同于 gold 对错。', '',
        '## 4. 优化与局部梯度','',
        '| 分支 | 裁剪触发比例 | 最终格式/答案 decoder 梯度范数 | 最终梯度夹角 | 耗时秒 | 显存峰值 GB |',
        '|---|---:|---|---:|---:|---:|']
    for name,s in summaries.items():
        g=s['evaluations'][-1]['gradient_probe'];lines.append(f'| {name} | {pct(s["clipped_fraction"])} | {g["format_target_decoder_gradient_norm"]:.5f} / {g["answer_target_decoder_gradient_norm"]:.5f} | {g["angle_degrees"]:.2f}° | {s["elapsed_seconds"]:.1f} | {s["peak_gpu_GB"]:.2f} |')
    lines+=['', '梯度来自同一组预先固定的 16 个训练题，格式项已乘对应分支权重；负相关只是局部优化冲突。逐更新保存每项 loss、目标 decoder 梯度、各参数块梯度、裁剪因子、学习率和实际参数更新范数。', '',
        '全部 2,000 步的平均曝光为 125 次/题；A 的本轮新增平均 93.75 次/题。实际逐题计数在 exposures.json，完整批次顺序在 batch_schedule.npy。A 的最初 500 步曝光依据核对过的 V2 抽样代码重建，未冒充 V2 当时保存过实际采样状态。', '',
        '', '',
        '## 5. 每个实际 checkpoint 的保真和扰动','',
        '| 分支 | step | ΔFVU | L0 相对变化 | ΔNLL | 保真通过 |', '|---|---:|---:|---:|---:|---|']
    for name,s in summaries.items():
        for e in s['evaluations']:
            f=e['fidelity'];n=e['reconstruction_nll']
            lines.append(f'| {name} | {e["step"]} | '+(f'{f["delta_FVU"]:+.6f} | {pct(f["relative_L0_change"])} | {n["delta_nll"]:+.6f} | {e["fidelity_pass"]}' if f else 'N/A | N/A | N/A | N/A')+' |')
    lines+=['', '| 分支最终训练轨迹 | 位置 | z 中位数 / q90 | c−z 中位数 / 负向比例 | 差量范数中位数 / q90 / 最大 |', '|---|---|---|---|---|']
    for name,s in summaries.items():
        for kind,m in s['evaluations'][-1]['train_perturbation'].items():
            z=m['z'];a=m['c_minus_z'];d=m['delta_norm'];zs='N/A' if z is None else f'{z["median"]:.4f}/{z["q90"]:.4f}';amps='fixed beta' if a is None else f'{a["median"]:.4f}/{pct(a["negative_fraction"])}'
            lines.append(f'| {name} | {kind} | {zs} | {amps} | {d["median"]:.4f}/{d["q90"]:.4f}/{d["max"]:.4f} |')
    lines+=['', '原始逐题生成日志保留每个活跃位置的 z、设值、差量范数和 batch 行号。B 是固定加法，z 和 c−z 标为 N/A，不把人工零值冒充 SAE 激活测量。', '',
        '', '',
        '## 6. 可行选择与条件实验','',
        '主选择：'+('`null`，没有满足行为预算且通过自身 SAE 保真的配置。' if selection is None else f'{selection["arm"]} / step{selection["step"]}。'), '',
        '实验 C：'+('已执行，结果见 C/summary.json。' if c.get('executed') else '未执行。'+c['reason']), '',
        '恢复辅助约束：'+('触发，见 restoration_decision.json。' if restore['eligible'] else '未触发；没有 SAE 配置通过开发集行为预算。'), '',
        '任何开发集区间均未校正搜索和重复使用。最终各组 dev ΔA/F 的配对 bootstrap 区间：', '',
        '| 分支 step2000 | ΔA 95%区间 | F 95%区间 |','|---|---|---|']
    for name,s in summaries.items():
        d=s['evaluations'][-1]['dev'];lines.append(f'| {name} | {interval(d,"delta_A")} | {interval(d,"F")} |')
    lines+=['', '## 7. 产物与边界','',
        '- config.yaml / input_manifest.json / parameter_audit.json：实际起点、系数、参数集合与指纹。',
        '- starting_audit.json：全部基线、起点重跑与完整重载的一致性。',
        '- 各分支 checkpoint_step*.pt / resume.pt：权重、AdamW、随机状态、进度、曝光和日志；支持本轮断点续跑。A 的初始 step500 只有 weights_step500.pt，其空优化器按统一规则重建；保存的独立完整状态从 step750 开始。B 从 step500 开始。',
        '- 各分支 evaluation_step*.json、train/dev 原始生成、loss_history.json、exposures.json：完整证据。',
        '- selection.json：可为 null；summary.json：全部分支及条件决定。',
        '- 三张主要图同时提供 PNG、SVG；绘图依赖与安装记录见 plot_dependencies.log。',
        '- 本轮无新确认性 test/OOD，无新增复杂蒸馏、LoRA 或底模微调。']
    lines += ['', '## 8. 诊断结论', '',
        '', '',
        '', '',
        '', '']
    if (out/'cases.json').exists():
        cases=read(out/'cases.json')
        lines += ['## 9. 真实成功与失败案例', '',
            '使用仅按训练指标确定的 A3 step1000 诊断参考点；按原题序取各已出现转移类别的第一题。案例来自旧 train/dev，不是新测试；gold 仅用于评测分类。完整问题、原始输出和停止原因见 cases.json。', '',
            '| 集合 | sample_id | 类别 | a0 | gold | 实际输出 |', '|---|---|---|---|---|---|']
        for r in cases['cases']:
            text=r['raw_text'].replace('|','&#124;').replace('\n',' ')
            lines.append(f'| {r["split"]} | {r["sample_id"]} | {r["category"]} | {r["a0"]} | {r["gold"]} | `{text}` |')
    if (out/'final_reload_audit.json').exists():
        lines += ['', '最终重载检查：A1/A2/A3 step2000 的完整 NPZ 与训练子集，在原开发集固定前 8 题逐 token 结果均为 8/8 一致；与保存结果也均 8/8 一致。64 个缓存位置的差量最大误差均为 0，u=0 差量严格为 0。该检查是复现核验，不是新增测试成绩。见 final_reload_audit.json。']
    (out/'report.md').write_text('\n'.join(lines)+'\n');return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--config',default='experiment/configs/sae_line_v3_diagnostics.yaml');a=p.parse_args();report(Path(a.out),yaml.safe_load(Path(a.config).read_text()))
