"""Fixed-endpoint V6.2 report and audit; no training, selection, or generation."""
import argparse,math,time
from pathlib import Path
import numpy as np
import torch
from experiment.src.v6_faithfulness_metrics import read,read_rows,dump,sha,harm_upper
from experiment.src.v6_faithfulness_model import tensor_sha
from experiment.src.run_v6_1_strength_alignment import equal,guard,OLD,CS
from experiment.src.run_v6_2_repair_pressure import OUT,PREV,METHODS,metrics
from experiment.src.v6_2_statistics import statistics
STEPS=[0,500,1000,1500,2000]
NAMES={'F':'Full','S':'Selective','W':'Weight-matched'}

def main(out):
    guard(out);p=read(out/'protocol.json');cfg=p['config'];base=read_rows(OLD/'baseline/dev.jsonl');trainbase=read_rows(OLD/'baseline/train.jsonl');tr=read_rows(OLD/'data/train.jsonl');btr={x['sample_id']:x for x in trainbase}
    manifest=read(out/'probe_manifest.json');ids=set(manifest['sample_ids']);assert sha(out/'probe_manifest.json')==sha(PREV/'probe_manifest.json')
    pc={c:dict(n=sum(x['sample_id'] in ids and x['condition']==c for x in tr),r=sum(x['sample_id'] in ids and x['condition']==c and btr[x['sample_id']]['em'] for x in tr),q=sum(x['sample_id'] in ids and x['condition']==c and btr[x['sample_id']]['em'] and btr[x['sample_id']]['completed_normally'] for x in tr)) for c in CS}
    done={};ev={};train_ev={};cp={};pred={};grad=[];repro=[];init=torch.load(OLD/'initialization.pt',map_location='cpu',weights_only=False)['direction'];schedules=[];reloads=0;identityn=0;gradient_errors=[]
    for m in METHODS:
        f=out/f'runs/{m}/42';done[m]=read(f/'complete.json');d=done[m]
        assert d['steps']==d['adam_step']==d['formal_updates']==2000 and d['model_fingerprint_before']==d['model_fingerprint_after']==p['model_fingerprint']
        schedule=read(f/'schedule.json');schedules.append(schedule);hist=read(f/'history.json');assert [h['step'] for h in hist]==list(range(1,2001))
        assert all(h['train_multiplier']==2 and abs(h['direction_norm']-1)<1e-5 and math.isfinite(h['loss']) for h in hist)
        expected_counts={c:dict(presented=sum(len(b[c]) for b in schedule),nonzero=sum(1 for b in schedule for sid in b[c] if c=='U' or m!='S' or btr[sid]['em']),coeff=sum(1. if c=='U' or m=='F' else float(btr[sid]['em']) if m=='S' else cfg['schedule_weights'][c] for b in schedule for sid in b[c])) for c in CS}
        for c in CS:
            actual=d['coefficients'][c];e=expected_counts[c];assert actual['presented']==e['presented'] and actual['nonzero_ce_coefficients']==e['nonzero']
            assert abs(actual['ce_coefficient_sum']-e['coeff'])<1e-3
        for s in STEPS:
            cp[m,s]=torch.load(f/f'checkpoint_step{s}.pt',map_location='cpu',weights_only=False);c=cp[m,s]
            assert c['step']==s and c['beta']==p['beta'] and c['protocol_sha256']==sha(out/'protocol.json') and c['schedule_sha256']==sha(f/'schedule.json')
            if s==0:assert equal(c['direction'],init) and not c['optimizer']['state']
            else:assert all(int(x['step'])==s for x in c['optimizer']['state'].values())
            rows=read_rows(f/f'dev_step{s}_m2.jsonl');assert [x['sample_id'] for x in rows]==[x['sample_id'] for x in base];pred[m,s]=rows
            meta=read(f/f'dev_step{s}_m2.metadata.json');assert meta['direction_sha256']==tensor_sha(c['direction']) and meta['multiplier']==2
            e=read(f/f'evaluation_step{s}.json');assert e['metrics']==metrics(base,rows);assert e['reload_matches']==24;reloads+=24;ev[m,s]=e
            if e['reproduction']:repro.append(dict(step=s,**e['reproduction']))
            g=read(f/f'probe_step{s}_m2.json');assert g['state_unchanged'] and g['probe_multiplier']==2
            assert all(g['parts'][c][key]==pc[c][key] for c in CS for key in ['n','r','q'])
            raw=torch.load(f/f'probe_step{s}_m2.pt',map_location='cpu',weights_only=False);assert equal(raw['direction'],cp[m,s]['direction'])
            vec=raw['gradients'];dd=raw['direction'];tan=raw['tangent_gradients']
            assert equal(vec['CE_common'],vec['U']+vec['P_full']) and equal(vec['total_actual'],vec['CE_actual']+vec['K'])
            for key in ['keep','repair','K','P_actual','P_full']:
                assert torch.allclose(vec[key],sum(vec[c+'_'+key] for c in CS[1:]),rtol=1e-6,atol=1e-7)
            if m=='F':assert equal(vec['P_actual'],vec['P_full'])
            if m=='S':assert equal(vec['P_actual'],vec['keep'])
            for key in vec:assert torch.allclose(tan[key],vec[key]-dd*torch.dot(dd,vec[key]),rtol=2e-5,atol=2e-7)
            error=float((vec['P_full']-vec['keep']-vec['repair']).norm());assert abs(error-g['full_vs_split_gradient_l2'])<1e-6
            gradient_errors.append(g['full_vs_split_gradient_relative']);grad.append(dict(step=s,**g))
        rr=read_rows(f/'train_step2000_m2.jsonl');assert [x['sample_id'] for x in rr]==[x['sample_id'] for x in trainbase]
        e=read(f/'train_evaluation.json');assert e['metrics']==metrics(trainbase,rr) and e['reload_matches']==24;reloads+=24;train_ev[m]=e
        for split in ['train','dev']:assert d['identity'][split]['matches']==24;identityn+=24
    assert all(x==schedules[0] for x in schedules) and schedules[0]==read(OLD/'runs/B5/42/schedule.json')
    assert all(pred[m,0]==pred['F',0] for m in METHODS)
    assert len({d['ce_input_tokens'] for d in done.values()})==1 and len({d['kl_both_branches_input_tokens'] for d in done.values()})==1
    assert all(d['forward_costs']['formal_training/ce']==done['F']['forward_costs']['formal_training/ce'] and d['forward_costs']['formal_training/kl_both_branches']==done['F']['forward_costs']['formal_training/kl_both_branches'] for d in done.values())
    comparisons=[]
    def distance(a,b):
        a=a.double();b=b.double();return dict(cosine=float(torch.dot(a,b)/(a.norm()*b.norm())),l2=float((a-b).norm()))
    for s in STEPS:
        v=dict(step=s,vs_initial={m:distance(cp[m,s]['direction'],init) for m in METHODS},pairs={})
        for a,b in [('F','S'),('W','S'),('F','W')]:
            vv=distance(cp[a,s]['direction'],cp[b,s]['direction']);vv['output_changes']={}
            for c in CS+['all']:
                pairs=[(x,y) for x,y in zip(pred[a,s],pred[b,s]) if c=='all' or x['condition']==c]
                vv['output_changes'][c]=dict(n=len(pairs),normalized_changes=sum(x['normalized_answer']!=y['normalized_answer'] for x,y in pairs),token_changes=sum(x['generated_token_ids']!=y['generated_token_ids'] for x,y in pairs),correct_to_wrong=sum(x['em'] and not y['em'] for x,y in pairs),wrong_to_correct=sum(not x['em'] and y['em'] for x,y in pairs))
            v['pairs'][a+'/'+b]=vv
        comparisons.append(v)
    stats=statistics(base,{m:pred[m,2000] for m in METHODS});assert stats['metrics']['H_NO']['methods']['F']['baseline_correct']==78
    dump(out/'paired_statistics.json',stats);dump(out/'gradient_diagnostics.json',dict(probe_manifest_sha256=sha(out/'probe_manifest.json'),counts=pc,records=grad));dump(out/'direction_diagnostics.json',comparisons)
    audit=dict(status='PASS',formal_updates=sum(d['formal_updates'] for d in done.values()),temporary_updates=read(out/'precheck/complete.json')['temporary_updates'],checkpoints=len(cp),dev_prediction_sets=len(pred),dev_predictions=sum(len(v) for v in pred.values()),train_prediction_sets=3,train_predictions=sum(len(read_rows(out/f'runs/{m}/42/train_step2000_m2.jsonl')) for m in METHODS),probe_records=len(grad),reload_matches=reloads,identity_matches=identityn,same_schedule=True,same_CE_forward_exposure=True,same_KL_forward_exposure=True,r_and_q_distinct_fields=True,W_S_cumulative_coefficient_match=True,W_not_S_per_step=True,common_initialized_step0_equal=True,model_frozen=True,diagnostics_preserve_state=True,weighted_gradient_and_metric_recomputation=True,max_probe_full_vs_split_gradient_relative=max(gradient_errors),F_reproduction_exact=all(x['direction_exact'] and x['token_matches']==x['input_boundary_matches']==420 for x in repro),reproduction=repro,primary_H_NO_cluster_bootstrap=True,NO_independent_binomial_bound_used=False,no_test_or_general_evaluation=True)
    if not audit['F_reproduction_exact']:audit['status']='PASS_WITH_REPRODUCTION_DEVIATION'
    assert (audit['formal_updates'],audit['temporary_updates'],audit['checkpoints'],audit['dev_prediction_sets'],audit['dev_predictions'],audit['train_predictions'])==(6000,6,15,15,6300,3204)
    dump(out/'completion_audit.json',audit)
    costs={m:dict(physical_gpu=d['physical_gpu'],training_seconds=d['training_seconds'],process_seconds=d['elapsed_seconds'],peak_gpu_bytes=d['peak_gpu_bytes'],forward_costs=d['forward_costs'],exposures=d['coefficients']) for m,d in done.items()}
    costs['precheck']=read(out/'precheck/complete.json')['forward_costs'];costs['execution']=read(out/'execution.json');costs['definition']='Model-forward positions counted with a read-only pre-hook, including padding and finished rows still evaluated during generation; not FLOPs. Backward decomposition adds compute but no additional forward exposure.'
    dump(out/'forward_costs.json',costs)
    # Exportable figures, using common fixed evaluation/probe strength only.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.dpi':150});figdir=out/'figures';figdir.mkdir(exist_ok=True);colors={'F':'#0072B2','S':'#D55E00','W':'#009E73'}
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for m in METHODS:
        axes[0].plot(STEPS,[100*ev[m,s]['metrics']['U']['accuracy'] for s in STEPS],marker='o',label=m+' '+NAMES[m],color=colors[m])
        axes[1].plot(STEPS,[100*ev[m,s]['metrics']['H_NO']['H'] for s in STEPS],marker='o',label=m+' '+NAMES[m],color=colors[m])
    axes[0].axhline(40,color='gray',linestyle='--');axes[0].set_ylabel('Dev U exact match (%)');axes[1].set_ylabel('Dev pooled N/O harm (%)')
    for a in axes:a.set_xlabel('Optimizer step');a.grid(alpha=.2);a.legend(fontsize=8)
    fig.suptitle('V6.2 fixed train/eval m=2; endpoint is step2000');fig.tight_layout();fig.savefig(figdir/'dev_trajectories.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4));xx=np.arange(3)
    for ax,key,label in [(axes[0],'U','U exact match (%)'),(axes[1],'H_NO','Pooled N/O harm (%)')]:
        ytr=[100*(train_ev[m]['metrics'][key]['accuracy'] if key=='U' else train_ev[m]['metrics'][key]['H']) for m in METHODS];ydv=[100*(ev[m,2000]['metrics'][key]['accuracy'] if key=='U' else ev[m,2000]['metrics'][key]['H']) for m in METHODS]
        ax.bar(xx-.18,ytr,.36,label='Train (descriptive)');ax.bar(xx+.18,ydv,.36,label='Dev');ax.set_xticks(xx,METHODS);ax.set_ylabel(label);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Fixed step2000, m=2; train and dev have different denominators');fig.tight_layout();fig.savefig(figdir/'train_dev.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for m in METHODS:
        points=[next(g for g in grad if g['method']==m and g['step']==s) for s in STEPS]
        axes[0].plot(STEPS,[g['cos_U_repair'] for g in points],marker='o',color=colors[m],label=m)
        axes[1].plot(STEPS,[g['cos_repair_keep_plus_K'] for g in points],marker='o',color=colors[m],label=m)
        axes[2].plot(STEPS,[g['tangent_norms']['total_actual'] for g in points],marker='o',color=colors[m],label=m)
    for ax,label in zip(axes,['cos(U, repair), tangent','cos(repair, keep + KL), tangent','Actual objective gradient tangent norm']):ax.set(xlabel='Optimizer step',ylabel=label);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Fixed 64-group train probe, m=2; gradients are not Adam update attribution');fig.tight_layout();fig.savefig(figdir/'gradient_conflict.png');plt.close(fig)
    def pct(v):return '不可估计' if v is None else f'{100*v:.2f}%'
    def pp(v):return '不可估计' if v is None else f'{100*v:+.2f}'
    def interval(v):return '不可可靠估计' if v['ci95'] is None else '['+', '.join(f'{100*x:+.2f}' for x in v['ci95'])+']'
    met=stats['metrics'];lines=['# V6.2 保护侧纠错监督实验报告','',f'输出目录：`{out.resolve()}`。三条件 seed42，各 2,000 步；训练/评价/诊断倍率均为 2。主终点固定 step2000，主保护指标为 N/O 合并原正确题损害 H_NO。没有选择中途最佳点。','', '## 1. 主终点：U 收益与 N/O 已有正确能力保持','', '| 条件 | U EM | U F1 | U 增益 | H_NO（损害/原正确） | N 损害 | O 损害 |','|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        v=ev[m,2000]['metrics'];lines.append(f'| {m} {NAMES[m]} | {pct(v["U"]["accuracy"])} | {pct(v["U"]["token_F1"])} | {pp(v["U"]["delta"])} pp | {pct(v["H_NO"]["H"])} ({v["H_NO"]["harms"]}/78) | {v["N"]["harms"]}/20 ({pct(v["N"]["H"])}) | {v["O"]["harms"]}/58 ({pct(v["O"]["H"])}) |')
    lines+=['','无控制开发集 U EM=40/100。H_NO 的 78 个实例包含同题 N/O 条件，不能看成 78 个独立问题；区间按原问题组重采样。F 是本轮重新训练的正式参照，旧 V6.1 D 仅用于复现核对。','', '## 2. 全部条件指标与保护分层计数','', 'EM/F1 沿用原 V6 归一化与别名，未增加事后匹配规则。H 是基线正确→错误率，Repair 是基线错误→正确率，pure_F 仅比较规范化答案是否改变，双方同为空不额外计变化。','', '| 条件 | 类型 | n | EM | F1 | H（损害/原正确） | Repair（修复/原错误） | pure_F | 异常率 | 预算耗尽 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def rows_table(values):
        result=[]
        for m in METHODS:
            for c in CS:
                v=values[m]['metrics'][c];result.append(f'| {m} | {c} | {v["n"]} | {pct(v["accuracy"])} | {pct(v["token_F1"])} | {pct(v["H"])} ({v["harms"]}/{v["baseline_correct"]}) | {pct(v["Repair"])} ({v["repairs"]}/{v["baseline_wrong"]}) | {pct(v["pure_F"])} | {pct(v["abnormal_rate"])} | {pct(v["budget_rate"])} |')
        return result
    lines+=rows_table({m:ev[m,2000] for m in METHODS})
    lines+=['','| 条件 | 保护组 | 保持正确 | 正确→错误 | 错误→正确 | 保持错误 |','|---|---|---:|---:|---:|---:|']
    for m in METHODS:
        for c in CS[1:]:
            v=ev[m,2000]['metrics'][c];lines.append(f'| {m} | {c} | {v["kept_correct"]} | {v["harms"]} | {v["repairs"]} | {v["kept_wrong"]} |')
    lines+=['','## 3. S/F、S/W 与 W/F 的固定比较','', '| 指标 | 比较 | 差值（pp） | 配对 95% CI（pp） | 无定义重采样比例 |','|---|---|---:|---|---:|']
    for key in ['U.EM','H_NO']+[f'{c}.{k}' for c in CS[1:] for k in ['EM','H','Repair']]+['H_macro']:
        for name,v in met[key]['contrasts'].items():lines.append(f'| {key} | {name} | {pp(v["estimate"])} | {interval(v)} | {pct(v["undefined_fraction"])} |')
    lines+=['',f'上述区间使用 {stats["clusters"]} 个开发问题组、10,000 次同步配对 bootstrap（seed=20260913）。所有条件与三方法使用同一组抽样。H_NO 没有使用假设独立二项实例的精确上界。其他 EM/F1/pure_F/异常/预算指标及差值在 `paired_statistics.json` 中完整保存。','',f'H_macro 只作描述：F={pct(ev["F",2000]["metrics"]["H_macro"])}，S={pct(ev["S",2000]["metrics"]["H_macro"])}，W={pct(ev["W",2000]["metrics"]["H_macro"])}。其 bootstrap 无定义比例={pct(met["H_macro"]["contrasts"]["S-F"]["undefined_fraction"])}，区间不能可靠估计；未删除无定义抽样。','',f'![开发轨迹]({(figdir/"dev_trajectories.png").resolve()})','', '## 4. 训练集与开发集差距','', '完整训练集只在最终检查点生成一次，用于描述训练题上的保持与迁移，不参与选模，也不作为独立验证证据。train 和 dev 难度、基线正确率及分母不同，不能仅凭两者绝对差值断言因果。','', '| 条件 | 数据 | U EM | U 增益 | H_NO（损害/原正确） | N H | O H | D1 H | D2 H |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        for split,e in [('train',train_ev[m]),('dev',ev[m,2000])]:
            v=e['metrics'];lines.append(f'| {m} | {split} | {pct(v["U"]["accuracy"])} | {pp(v["U"]["delta"])} pp | {pct(v["H_NO"]["H"])} ({v["H_NO"]["harms"]}/{v["H_NO"]["baseline_correct"]}) | '+' | '.join(f'{pct(v[c]["H"])} ({v[c]["harms"]}/{v[c]["baseline_correct"]})' for c in CS[1:])+' |')
    lines+=['',f'![训练与开发]({(figdir/"train_dev.png").resolve()})','','完整训练集逐组结果：','','| 条件 | 类型 | n | EM | F1 | H（损害/原正确） | Repair（修复/原错误） | pure_F | 异常率 | 预算耗尽 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']+rows_table(train_ev)
    lines+=['','## 5. keep/repair 梯度、方向与实现核验','', '诊断复用 V6.1 的固定 64 问题组 probe；keep、repair 共同使用完整保护组分母及 1/4 权重。正式 F 的 backward 顺序保持 V6.1 D 不变。以下末步值都在共同 m_probe=2 下计算，原始与切向向量保存于各检查点的 `probe_step*_m2.pt`。','', '| 条件 | L_U | L_keep | L_repair | L_K | 实际保护 CE | 实际 keep | 实际 repair |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        g=next(x for x in grad if x['method']==m and x['step']==2000);lines.append('| '+m+' | '+' | '.join(f'{g[k]:.6g}' for k in ['L_U','keep','repair','KL','CE_actual','keep_actual','repair_actual'])+' |')
    lines+=['','| 条件 | cos(U,keep) | cos(U,repair) | cos(keep,repair) | cos(repair,keep+KL) |','|---|---:|---:|---:|---:|']
    for m in METHODS:
        g=next(x for x in grad if x['method']==m and x['step']==2000);lines.append('| '+m+' | '+' | '.join('不可估计' if g[k] is None else f'{g[k]:.6f}' for k in ['cos_U_keep','cos_U_repair','cos_keep_repair','cos_repair_keep_plus_K'])+' |')
    lines+=['','上述余弦均使用切向分量。负余弦表示局部梯度冲突，不足以证明纠错是全部损害的原因；这些量不是 AdamW 预条件和单位范数投影后独立更新贡献。阈值固定 1e−10，近零范数不加 epsilon 制造极端比值。','', '| 条件 | 梯度 | 原始范数 | 切向范数 |','|---|---|---:|---:|']
    for m in METHODS:
        g=next(x for x in grad if x['method']==m and x['step']==2000)
        for k in ['U','keep','repair','K','P_actual','total_actual']:lines.append(f'| {m} | {k} | {g["raw_norms"][k]:.6g} | {g["tangent_norms"][k]:.6g} |')
    lines+=['',f'![梯度冲突轨迹]({(figdir/"gradient_conflict.png").resolve()})','',f'keep/repair 与完整保护 CE 的独立反向传播存在 BF16 舍入；15 个 probe 上 `‖g_full−g_keep−g_repair‖/‖g_full‖` 最大为 {max(gradient_errors):.6g}，已逐点记录。损失分母未改变，未把拆分反向传播用于正式 F 更新。探针真实策略总梯度、每步实际裁剪前梯度范数和投影后方向更新范数分别保存在 probe 与 history 中。','', '| step | F/S cosine | F/S L2 | W/S cosine | W/S L2 | F/W cosine | F/W L2 |','|---|---:|---:|---:|---:|---:|---:|']
    for d in comparisons:lines.append('| '+str(d['step'])+' | '+' | '.join(f'{d["pairs"][pair][key]:.8f}' for pair in ['F/S','W/S','F/W'] for key in ['cosine','l2'])+' |')
    lines+=['','各方向相对初始化的距离及逐题答案/正确性变化在 `direction_diagnostics.json`；按保护组划分的 keep/repair/KL 损失、梯度和 r/q 在 `gradient_diagnostics.json`。','', '| 保护组 | 曝光槽位 | r=1 曝光 | W 固定系数 | S 累计系数 | W 累计系数（理论） |','|---|---:|---:|---:|---:|---:|']
    for c,v in p['schedule_coefficients'].items():lines.append(f'| {c} | {v["presented"]} | {v["correct_exposures"]} | {v["p_g"]} | {v["S_coefficient_sum"]} | {v["W_coefficient_sum"]} |')
    lines+=['','| 条件 | 全部呈现曝光 | 非零 CE 系数曝光 | CE 系数累计（不含宏平均权重） | CE padded 前向位置 | KL 双分支 padded 前向位置 | 训练秒数 | 进程秒数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,d in done.items():
        v=d['coefficients'];cost=d['forward_costs'];lines.append(f'| {m} | {sum(x["presented"] for x in v.values())} | {sum(x["nonzero_ce_coefficients"] for x in v.values())} | {sum(x["ce_coefficient_sum"] for x in v.values()):.6f} | {cost["formal_training/ce"]["padded_positions"]} | {cost["formal_training/kl_both_branches"]["padded_positions"]} | {d["training_seconds"]:.1f} | {d["elapsed_seconds"]:.1f} |')
    lines+=['', 'W 的系数采用 FP32 进入损失，日志累计可能与理论总和有末位舍入；审计允许累计误差小于 0.001。W 匹配 S 的累计损失系数，不匹配损失值、梯度范数、噪声或 Adam 更新。S 的零权重样本依然执行 CE 前向与零系数反向传播，未替换或补抽样本。','',f'仅使用 GPU6/7：F/W 在 GPU6，S 在 GPU7；共享 GPU 的进程耗时不能相加作为独占 GPU 时间。本轮墙钟 {costs["execution"]["wall_seconds"]:.1f} 秒（预检、训练、评价和诊断，不含报告排版）。每进程峰值显存：'+ '；'.join(f'{m}={done[m]["peak_gpu_bytes"]/2**30:.2f} GiB' for m in METHODS)+'。实际模型前向位置由只读 hook 计数，包含 padding 和生成中仍参与计算的已结束行，完整分类见 `forward_costs.json`；诊断反向拆分开销单独在 probe 计时记录。','',f'完成审计：**{audit["status"]}**。6,000 次正式更新＋6 次临时更新；15 个检查点、6,300 条正式 dev 生成、3,204 条最终 train 生成、15 次正式梯度诊断；重载匹配 {reloads} 条，关闭控制/无 hook/旧基线一致性匹配 {identityn} 条。底模前后指纹一致，r/q 独立保存，训练保护样本 r=1 但 q=0 的数量为 0。','',f'F 对 V6.1 D 的全部 5 个共同保存点（含 step0），方向与 420 条 dev 输出逐 token 全部复现：**{audit["F_reproduction_exact"]}**。新生成指标已独立从逐题文件重新计算并与日志核对。','', '## 6. 假设判断与限制','', '| 预设探索性条件 | 结果 |','|---|---|']
    labels={'target_preserved':'S 的 U EM 相对 F/W 各不低超过 2pp，且基线增益至少 10pp','at_least_two_fewer_NO_harms':'S 相对 F/W 各至少减少 2 个 N/O 原正确实例损害','no_N_or_O_harm_transfer':'S 的 N/O 单组损害均不高于 F/W'}
    for k,v in stats['exploratory_checks'].items():lines.append(f'| {labels[k]} | {"满足" if v else "不满足"} |')
    sf=met['H_NO']['contrasts']['S-F'];sw=met['H_NO']['contrasts']['S-W'];hf=met['H_NO']['methods']['F']['harms'];hs=met['H_NO']['methods']['S']['harms'];hw=met['H_NO']['methods']['W']['harms']
    if stats['exploratory_screen_pass']:verdict='达到预先固定的探索性点估计筛选：按基线正确性取消纠错 CE 在本开发集上具有超出等累计系数减权的保持收益，且目标收益近似保留。仍需新数据和多种子确认。'
    elif hs>=hf:verdict=''
    elif hs>=hw:verdict='S 相对 F 的主保护有所改善，但未优于等累计权重 W；证据更符合减弱保护 CE 的解释，尚不能归因于按基线正确性定向筛选。'
    else:verdict='S 的主保护损害低于 F/W，但未满足全部预设目标保持、改善幅度或分组约束，不能判为达到本轮筛选。'
    lines+=['',f'**{verdict}** 主终点 N/O 损害 F/S/W={hf}/{hs}/{hw}（共同分母 78），S−F={pp(sf["estimate"])}pp，S−W={pp(sw["estimate"])}pp。','']
    worsening=[]
    for c in ['D1','D2']:
        v=ev['S',2000]['metrics'][c]
        for other in ['F','W']:
            ref=ev[other,2000]['metrics'][c]
            if v['harms']>ref['harms']:worsening.append(f'{c}：S {v["harms"]}/{v["baseline_correct"]}，{other} {ref["harms"]}/{ref["baseline_correct"]}')
    lines += [('首要干扰限制：'+ '；'.join(worsening)+'。即使 N/O 改善，也不能抵消这些退化，更不能声称干扰鲁棒性改善。') if worsening else '']
    lines+=['','目标效能与纠错收益的实际取舍：']
    for other in ['F','W']:
        de=met['U.EM']['contrasts']['S-'+other]['estimate'];lines.append(f'- S−{other} 的 U EM 差值为 {pp(de)}pp；N/O/D1/D2 Repair 差值依次为 '+ '、'.join(pp(met[f'{c}.Repair']['contrasts']['S-'+other]['estimate'])+'pp' for c in CS[1:])+'。')
    train_sf=train_ev['S']['metrics']['H_NO']['H']-train_ev['F']['metrics']['H_NO']['H'];train_sw=train_ev['S']['metrics']['H_NO']['H']-train_ev['W']['metrics']['H_NO']['H']
    lines+=['',f'训练题 H_NO 的 S−F={pp(train_sf)}pp、S−W={pp(train_sw)}pp；开发题对应为 {pp(sf["estimate"])}pp、{pp(sw["estimate"])}pp。两类结果分别呈现，训练改善不自动构成开发保持证据。','', '本轮只有 seed42，复用既有开发集；配对区间不包含种子不确定性，也未校正历次使用开发集的影响。D1 的基线正确分母只有 2，D2 为 9；相应零分母 bootstrap 已按约定标记，未删除后发布普通区间。没有运行旧测试集、D3–D5、MMLU/GSM8K/Alpaca。结果不表示已解决论文的鲁棒特异性问题。','', '固定预算、规定生成和诊断已完成。本轮在此停止，不追加权重、归一化、数据或结构实验。','', '## 产物索引','']
    for title,path in [('配置',Path('experiment/configs/neurosep_v6_2_repair_pressure.yaml')),('运行入口',Path('experiment/src/run_v6_2_repair_pressure.py'))]+[(name,out/name) for name in ['protocol.json','masks_weights.json','gradient_diagnostics.json','direction_diagnostics.json','paired_statistics.json','completion_audit.json','forward_costs.json']]:lines.append(f'- [{title}]({path.resolve()})')
    text='\n'.join(lines)+'\n';(out/'report.md').write_text(text);Path('result_exp_V6_2_repair_pressure.md').write_text(text)
    dump(out/'report_manifest.json',dict(files={str(x):sha(x) for x in [Path(__file__),Path('experiment/src/v6_2_statistics.py'),out/'report.md',Path('result_exp_V6_2_repair_pressure.md'),out/'completion_audit.json',out/'paired_statistics.json']},generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(verdict,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(OUT));a=ap.parse_args();main(Path(a.out))
