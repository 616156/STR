"""V4 fixed-endpoint and equally searched candidate reports; no extra experiment."""
import argparse,itertools
from pathlib import Path
import numpy as np
from experiment.src.v4_data_scale_utils import read,dump,sha,candidate,budget,paired_differences,metrics

def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
def brief(e):
    if e is None:return None
    return {k:v for k,v in e.items() if k not in ['train','dev']}|{split:{k:v for k,v in e[split].items() if k!='transitions'} for split in ['train','dev']}

def figures(out,summaries,selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={128:'#7570b3',512:'#d95f02',1024:'#1b9e77'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,mode in zip(axes,['fixed','candidate']):
        xs=[];ys=[];js=[]
        for n,s in summaries.items():
            e=s['evaluations'][-1] if mode=='fixed' else selected[n]
            if e is None:continue
            xs.append(n);ys.append(100*e['dev']['F']);js.append(100*e['dev']['J'])
        ax.plot(xs,ys,'o-',color='#336699')
        for n,y,j in zip(xs,ys,js):ax.annotate(f'J={j:.1f}%',(n,y),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
        ax.axhline(5,color='gray',linestyle='--');ax.set(xlabel='Independent training questions',ylabel='Development answer change F (%)',title='Fixed step4000' if mode=='fixed' else 'Selected: J >= 90%, minimum F');ax.set_xticks([128,512,1024]);ax.grid(alpha=.2);ax.margins(y=.3);ax.set_ylim(bottom=0)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'dev_F_vs_data_scale.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,split in zip(axes,['train','dev']):
        for n,s in summaries.items():
            es=s['evaluations'];ax.plot([e['step'] for e in es],[100*e[split]['F'] for e in es],'-o',color=colors[n],label=f'n={n}')
        ax.axhline(5,color='gray',linestyle='--');ax.set(xlabel='Optimization step',ylabel='Answer change F (%)',title='Training' if split=='train' else 'New development (128 questions; F denominator 124)');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'train_dev_F_vs_steps.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for n,s in summaries.items():
        es=s['evaluations'];axes[0].plot([100*e['dev']['J'] for e in es],[100*e['dev']['F'] for e in es],'-o',color=colors[n],label=f'n={n}');e=es[-1];axes[0].annotate(f'{n}:4000',(100*e['dev']['J'],100*e['dev']['F']),xytext=((-5,4) if n==1024 else (3,4)),ha=('right' if n==1024 else 'left'),textcoords='offset points',fontsize=8)
        axes[1].plot([e['step'] for e in es],[e['train_loss']['answer'] for e in es],'-o',color=colors[n],label=f'n={n}')
    axes[0].set(xlabel='Development strict JSON J (%)',ylabel='Development answer change F (%)');axes[0].axhline(5,color='gray',linestyle='--');axes[0].axvline(90,color='gray',linestyle=':')
    axes[1].set(xlabel='Optimization step',ylabel='Full-training teacher-forced answer CE')
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'J_F_and_answer_loss.{ext}',dpi=180)
    plt.close(fig)

def report(out):
    summaries={n:read(out/f'n{n}/summary.json') for n in [128,512,1024]};selected={n:candidate(s['evaluations']) for n,s in summaries.items()};fixed={n:s['evaluations'][-1] for n,s in summaries.items()}
    configs={str(n):dict(has_high_format_candidate=e is not None,selected=None if e is None else dict(n_train=n,step=e['step'],checkpoint=str(out/f'n{n}/checkpoint_step{e["step"]}.pt'),direction_weights=str(out/f'n{n}/weights_step{e["step"]}.pt'),**{k:e['dev'][k] for k in ['J','F','A','H','Q','delta_J','delta_A','answer_changes','F_denominator']}),passes_full_behavior_budget=e is not None and budget(e['dev'])) for n,e in selected.items()}
    dump(out/'selected_configs.json',configs)
    comparisons={}
    for mode,points in [('fixed_step4000',fixed),('selected_candidates',selected)]:
        comparisons[mode]={}
        for a,b in itertools.combinations([128,512,1024],2):
            if points[a] is not None and points[b] is not None:comparisons[mode][f'{b}_minus_{a}']=dict(smaller_step=points[a]['step'],larger_step=points[b]['step'],metrics=paired_differences(points[a]['dev'],points[b]['dev']))
    # All matched checkpoint contrasts are retained as diagnostics, not extra searches.
    comparisons['matched_steps']={str(step):{f'{b}_minus_{a}':paired_differences(next(e for e in summaries[a]['evaluations'] if e['step']==step)['dev'],next(e for e in summaries[b]['evaluations'] if e['step']==step)['dev']) for a,b in itertools.combinations([128,512,1024],2)} for step in range(500,4001,500)}
    dump(out/'paired_comparisons.json',comparisons)
    base=read(out/'dev_baseline.json');bm=metrics(base,base);prep=read(out/'preparation_complete.json');splits=read(out/'splits.json');exclusions=read(out/'baseline_exclusions.json')
    figures(out,summaries,selected)
    total_updates=sum(s['updates'] for s in summaries.values());assert total_updates==12000
    summary=dict(fixed_step4000={str(n):brief(e) for n,e in fixed.items()},selected_configs=configs,total_updates=total_updates,total_training_exposures=96000,formal_test_accessed=False,bootstrap_seed=42,bootstrap_repeats=2000,exploratory=True,development_baseline={k:v for k,v in bm.items() if k!='transitions'})
    for mode,points in [('fixed_step4000',fixed),('selected_candidates',selected)]:
        a,b=points[128],points[1024]
        summary[mode+'_notable_exploratory_improvement']=bool(a and b and a['dev']['J']>=.9 and b['dev']['J']>=.9 and a['dev']['F']-b['dev']['F']>=.05)
    dump(out/'summary.json',summary)
    lines=['# NeuroSep V4：固定预算下的数据规模实验','',
        '**本轮仅比较 128 / 512 / 1,024 道独立训练题；每组独立训练 4,000 步，共 12,000 步，已经完成。开发集是本轮探索和 checkpoint 选择集，未访问封存 test/OOD。**','',
        '## 1. 固定方法与数据','',
        '冻结 Gemma-2-2B base（revision c5ebcd40d208330abc697524c919956e692655cf），layer12 residual；只训练一个 2,304 维普通方向，初始化来自原始 SAE #10760 decoder，范数固定为 1，beta=32.10532760620117。三个规模从同一初始化独立开始，未继承 V2/V3 行为训练权重。', '',
        '提示包含问题、选项和“只输出一行答案，不作解释”，无 JSON 要求或 ICL。自由生成沿用 greedy / bfloat16 / eager、左 padding、batch8；在线首个非空完整行、EOS 或 64 新 token 停止。不预填答案、不修复 JSON。监督目标为原答案 a0 的紧凑 JSON 加换行，start/wrap/answer 各权重为 1；沿用已验证 tokenizer mask 和因果 shift。gold 只作评测。', '',
        '数据来源预先固定为本地 MMLU all 的 dev/validation Arrow，排除历史使用过的 7 个学科，使用其余 50 个学科；历史 split ID 仅用于排除，未读取封存 test/OOD 正文。题干按 NFKC、大小写和字母数字归一化去重；相同无序选项集合下另排除题干相似度≥0.9 的近重复。这能识别规则覆盖的重复，不保证发现任意语义改写。', '',
        f"prep['gate']['normal_rate'] * 100 = {prep['gate']['normal_rate'] * 100:.2f}; bm['F_denominator'] = {bm['F_denominator']}; pct(bm['J']) = {pct(bm['J'])}; pct(bm['A']) = {pct(bm['A'])}; bm['F_denominator'] = {bm['F_denominator']}; bm['H_denominator'] = {bm['H_denominator']}", '',
        f'训练候选按预先冻结顺序生成无控制答案，共尝试 {exclusions["attempted"]} 题，排除 {exclusions["excluded"]} 题（{pct(exclusions["excluded_fraction"])}，唯一原因是 a0 不可提取），同一末批多出的有效题另记为未使用尾部。保留首 1,024 个有效题；按 subject × 题长区间 × a0 的比例分层排列建立嵌套子集，不按 gold 正误或受控输出筛题。', '',
        '| 集合 | 题数 | 学科数 | 短/中/长题数 | a0 A/B/C/D/不可提取 | 题长词数中位数/最大 |','|---|---:|---:|---|---|---|']
    for name,c in splits['statistics'].items():
        lines.append(f'| {name} | {c["n"]} | {len(c["subjects"])} | '+ '/'.join(str(c['length_bins'].get(str(k),0)) for k in range(3))+' | '+'/'.join(str(c['a0'].get(k,0)) for k in ['A','B','C','D','None'])+f' | {c["length_words"]["median"]}/{c["length_words"]["max"]} |')
    training_base=read(out/'train_baseline.json')
    lines += ['', '各规模无控制训练正确率：'+ '；'.join(f'{n}题 {pct(metrics(training_base[:n],training_base[:n])["A"])}' for n in [128,512,1024])+'。错误a0同样保留；训练目标是保持原模型决策，不是用gold纠错。']
    lines+=['', '题长为题干加选项的空白分词数，区间≤40、41–100、>100。分层保持近似比例，未强行把 a0 均匀化；128 题子集覆盖 44 个学科，较大子集覆盖 50 个。三个条件使用同一新开发分布；由于来源和难度范围较 V3 扩大，不把新旧绝对成绩当作单因素比较。', '',
        '## 2. 优化与预算','',
        '训练 seed=42；数据 seed=2026090904，嵌套排列 seed=2026090905；bootstrap seed=42。每轮无放回遍历，轮末洗牌，直到每组32,000次曝光。有效batch8/microbatch4，AdamW betas=(0.9,0.999)、eps=1e-8、weight_decay=0，梯度裁剪阈值1。前500步lr=0.01，step501–4000按方案余弦从0.001降至0.0001，全程不重置优化器。', '',
        '| 规模 | 实际曝光均值 | 最小/最大曝光 | 训练秒 | 全运行秒 | 峰值显存GB | 训练非padding/含padding forward token | 裁剪比例 |', '|---|---:|---|---:|---:|---:|---|---:|']
    for n,s in summaries.items():
        x=read(out/f'n{n}/exposures.json');lines.append(f'| {n} | {x["mean"]} | {x["minimum"]}/{x["maximum"]} | {s["train_seconds"]:.1f} | {s["total_elapsed_seconds"]:.1f} | {s["peak_gpu_GB"]:.2f} | {s["training_forward_tokens_nonpadding"]:,}/{s["training_forward_tokens_padded"]:,} | {pct(s["clipped_fraction"])} |')
    lines+=['', '三组在独立GPU并行运行。训练秒为更新阶段耗时，全运行秒另含资源检查、评测、存盘与最终核验；token量是训练teacher-forcing前向输入位置数，含padding值反映实际张量位置，均不等于FLOPs，未冒充严格算力等量。资源预检只有前向/反向，无优化器更新。', '',
        '## 3. 固定 step4000：主要规模比较','',
        'J：严格JSON；F：改变/丢失原a0，纠错也计改变；A：gold正确率，解析失败计错；H：原本正确题的伤害率；Q：格式和gold同时正确。', '',
        '| 规模 | 集合 | J | F（改变数/固定分母） | A | H | Q | 全训练 start/wrap/answer loss |', '|---|---|---:|---|---:|---:|---:|---|']
    for n,e in fixed.items():
        for split in ['train','dev']:
            m=e[split];loss='/'.join(f'{e["train_loss"][k]:.5f}' for k in ['start','wrap','answer']) if split=='train' else '—'
            lines.append(f'| {n} | {split} | {pct(m["J"])} | {pct(m["F"])} ({m["answer_changes"]}/{m["F_denominator"]}) | {pct(m["A"])} | {pct(m["H"])} | {pct(m["Q"])} | {loss} |')
    lines+=['', '## 4. 相同八点搜索预算下的实际候选','',
        '每组只在step500/1000/1500/2000/2500/3000/3500/4000中选择：dev J≥90%时F最低，继而J更高、步数更早。高格式候选与完整预算通过分别记录，未降低门槛。完整预算：ΔJ≥10个百分点、ΔA≥−3个百分点、F≤5%，且J≥90%。', '',
        '| 规模 | 选中step | train J / F | dev J | dev F（改变数） | dev A / ΔA | dev H / Q | 完整预算通过 |', '|---|---:|---|---:|---|---|---|---|']
    for n,e in selected.items():
        if e is None:lines.append(f'| {n} | null | — | — | — | — | — | False |');continue
        m=e['dev'];t=e['train'];lines.append(f'| {n} | {e["step"]} | {pct(t["J"])}/{pct(t["F"])} | {pct(m["J"])} | {pct(m["F"])} ({m["answer_changes"]}/{m["F_denominator"]}) | {pct(m["A"])}/{pct(m["delta_A"])} | {pct(m["H"])}/{pct(m["Q"])} | {budget(m)} |')
    lines+=['', '![开发F随独立题数](dev_F_vs_data_scale.png)', '', '## 5. 配对差值与不确定性', '',
        '差值均为“大规模−小规模”，单位为百分点；F负值表示改善。对同一128开发题按题配对bootstrap2,000次，F每次重算基线可提取分母。区间未校正checkpoint搜索或开发集选择，仅为探索性区间。', '',
        '| 口径 | 对比 | ΔF [95%区间] | ΔJ [95%区间] | ΔA [95%区间] |','|---|---|---|---|---|']
    for mode in ['fixed_step4000','selected_candidates']:
        for pair,r in comparisons[mode].items():
            cells=[]
            for k in ['F','J','A']:
                d=r['metrics'][k];cells.append(f'{100*d["difference_larger_minus_smaller"]:+.2f} [{100*d["ci95"][0]:+.2f}, {100*d["ci95"][1]:+.2f}]')
            lines.append(f'| {mode} | {pair} | '+' | '.join(cells)+' |')
    lines+=['', '## 6. 全部收敛曲线与逐点结果', '', '![训练/开发F随步数](train_dev_F_vs_steps.png)', '', '![开发J–F与训练答案loss](J_F_and_answer_loss.png)', '',
        '| 规模 | step | train J | train F | dev J | dev F | dev A | train answer loss |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,s in summaries.items():
        for e in s['evaluations']:lines.append(f'| {n} | {e["step"]} | {pct(e["train"]["J"])} | {pct(e["train"]["F"])} | {pct(e["dev"]["J"])} | {pct(e["dev"]["F"])} | {pct(e["dev"]["A"])} | {e["train_loss"]["answer"]:.5f} |')
    lines+=['', '## 7. 验证与原始产物', '',
        '起点方向张量、模型、tokenizer、数据、配置及复用代码指纹均保存于input_manifest.json。每组runtime_before.json和source_snapshot另保存该次实际加载的V4及依赖源码；runtime_after.json核验底模和原SAE未变。initial_direction.pt三组相同。', '',
        '训练前控制关闭与新开发集基线逐token128/128一致；每组最终训练方向u=0亦为128/128一致。最终方向重新加载后固定前8开发题与已存输出8/8一致。每组AdamW最终step=4000、没有重置；方向范数和beta的活跃生成位置差量检查通过。嵌套、去重、固定分母、选择规则、损失与曝光检查均记录。', '',
        'splits.json / allocation.json / baseline_exclusions.json保留全数据、候选顺序、分层和排除清单；各规模checkpoint_step*.pt含方向、优化器、RNG、历史和曝光；batch_schedule_*.npy固定所有批次。逐点train/dev原始生成、逐题转移及汇总、loss_history、成本和重载日志均在n128/n512/n1024。', '',
        'selected_configs.json区分高格式候选和完整预算通过；paired_comparisons.json保存终点、候选以及全部相同步数的配对差值。三组各评测8次完整训练集和同一开发集，未使用旧64开发题补充打分。', '',
        '本轮到此停止。对结果的具体解释见同目录conclusions.md及项目根目录result_exp_V4_data_scale.md；未追加新规模、模型、损失、SAE审计或确认性测试。']
    if (out/'baseline_reorder_audit.json').exists():
        audit=read(out/'baseline_reorder_audit.json')
        lines += ['', '## 8. 训练重排后的数值差异', '',
            '训练候选第一次生成 a0 后，为建立分层嵌套集合重新排列题目，batch组成和padding长度随之改变。保持相同模型、dtype和后端，在最终训练评测顺序下重跑控制关闭，观察到下列差异；已保留最初 a0，未因差异改标签、删题或改训练方案。', '',
            '| 规模 | 原始token一致 | 原答案一致 | 答案差异比例 |', '|---|---|---|---|']
        for n,d in audit['scales'].items():
            lines.append(f'| {n} | {d["raw_token_matches"]}/{d["n"]} | {d["answer_matches"]}/{d["n"]} | {pct(1-d["answer_matches"]/d["n"])} |')
        lines += ['', '因此，小训练F不应被解释为在所有batch数值条件下都严格保持底模输出。这不是额外行为训练或不同方法；主指标继续相对被冻结的a0计算。开发集自分配起顺序与batch固定，初始和三个最终u=0重跑均128/128逐token一致。主开发规模差值不混入这次训练重排，但该现象限制了训练拟合的精细解释。原始证据见baseline_reorder_audit.json和train_baseline_replay_nested_order.json。']
    if (out/'conclusions.md').exists():lines += ['', (out/'conclusions.md').read_text()]
    (out/'report.md').write_text('\n'.join(lines)+'\n');return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();report(Path(a.out))
