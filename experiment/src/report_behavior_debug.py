"""Aggregate completed diagnostic arms and publish evidence with explicit scope."""
import json
from pathlib import Path
from .rank_sae_features import dump

def read(p):return json.loads(p.read_text())
def pct(x):return '—' if x is None else f'{x*100:.2f}%'
def report(root):
    candidates=[p for p in root.rglob('summary.json') if 'arm' in read(p)];arms=[]
    for p in candidates:
        sm=read(p);sm['directory']=str(p.parent);rows=read(p.parent/'generation_step500.json');objects=0;bad_values=[];norms=[];negative=0
        for row in rows:
            try:
                parsed=json.loads(row['answer_text']);objects+=isinstance(parsed,dict)
                if isinstance(parsed,dict) and parsed.get('answer') not in ['A','B','C','D']:bad_values.append(parsed.get('answer'))
            except (ValueError,TypeError):pass
            for e in row['intervention_events']:
                norms.append(e['delta_norm']);z=e['natural_z_mean_per_row'][e['batch_row']];negative+=z>e['set_value']
        sm.update(object_syntax_rate=objects/len(rows),illegal_answer_values=bad_values,actual_delta_norm_mean=sum(norms)/len(norms),actual_delta_norm_max=max(norms),negative_delta_fraction=negative/len(norms));arms.append(sm)
    order=['fixed_T_lr1e4','fixed_T_lr1e2','small_SAE_T','small_SAE_T_fast','large_fixed_T','large_SAE_T','free_delta_T','large_fixed_TP','large_SAE_TP','large_fixed_Ta0','large_SAE_full'];arms.sort(key=lambda x:order.index(x['arm']['name']))
    proto=read(root/'protocol_summary.json');grad=read(root/'gradient_audit.json');recheck=read(root/'validation_recheck'/'summary.json') if (root/'validation_recheck'/'summary.json').exists() else None
    dump(root/'aggregate.json',{'arms':arms,'protocol':proto,'gradient':grad,'validation_recheck':recheck,'formal_test_accessed':False})
    lines=['# SAE 排错实验结果与修改方案','', '**本报告是对旧训练失败的机制排查。所有行为监督使用原训练池中的同一组 8 题；完整约束组另使用旧训练池的 replay 和表示配对；不是新确认性实验，也不能把过拟合成功当成所有能力保持。**', '',
    '本轮分别检查停止协议、梯度通路、表示预热、控制强度、学习率、结构-only 目标，以及答案保持。未覆盖写入前一轮 checkpoint/报告；已知流程缺口的修复另列于末尾。', '',
    '## 1. 诊断范围及口径', '',
    '', '',
    '为隔离变量，核心训练仍使用旧版无 JSON 请求/无 ICL 的主 prompt、旧结束标记/EOS/64 token 停止规则，目标仍含原结束标记。新首行协议只在旧 discovery 24 题上单独对照。训练都使用 eager attention、确定性算法、关闭 TF32，并设置 CUBLAS_WORKSPACE_CONFIG=:4096:8。后端变更后的基线重新运行，不能直接把旧后端绝对准确率当成这里的基线。', '',
    '每组都从相同原始 decoder/SAE 初始化重新训练 500 步，不继承另一组的训练结果，也不做原来的 R/重构/稀疏预热。批量 8，microbatch=4，每步遍历全部 8 题。所有方法的行为分支使用相同题目和原答案；完整约束组的 R/rec/sparse 另外使用原 66 对表示配对和 20,000 个训练 replay 位置；日志记录 100/200/300/400/500 步。本文主表统一报告终点 step500，不在已见数据中挑最优点。', '',
    '', '',
    '## 2. 停止协议对照', '', '| discovery 条件 | 正常结束 | 可提取答案 | 正确率 | 严格 schema | 协议门槛 |', '|---|---:|---:|---:|---:|---|']
    for name,m in proto.items():lines.append(f'| {name} | {pct(m["completion_rate"])} | {pct(m["baseline_extractable"])} | {pct(m["A"])} | {pct(m["J"])} | {m["protocol_gate_pass"]} |')
    lines+=['', 'original_prompt_first_line 保持输入完全相同，仅在首个非空回答行完成时在线停止；one_line_instruction_first_line 另将结束标记说明替换为“只输出一行答案，不作解释”。规则只检查行结束，不检查 JSON/正确答案。', '',
    '', '',
    '## 3. 梯度实测', '', '| 旧 checkpoint 阶段 | 首 token NLL | 首 token → 目标 encoder 范数 | 首 token → 目标 decoder 范数 | T 与 P 梯度余弦 |', '|---|---:|---:|---:|---:|']
    for stage,d in grad.items():
        v=d['loss_gradients']['first'];lines.append(f'| {stage} | {v["value"]:.4f} | {v["target_encoder_norm"]:.6f} | {v["target_decoder_norm"]:.6f} | {d["cosine_T_vs_weighted_constraint"]["P"]:.4f} |')
    fd=grad['initial']['finite_difference_free_delta'];lines+=['',f'共享残差方向的首 token 自动微分方向导数为 {fd[0]["autograd_directional"]:.6f}；中心差分 ε=0.1、0.5 分别为 {fd[0]["central_difference"]:.6f}、{fd[1]["central_difference"]:.6f}。检查的是残差到 logits 的路径，不是对不连续 JumpReLU 阈值做通常有限差分。', '',
    '', '',
    '', '',
    '', '',
    '## 4. 极小训练集容量与答案值对照', '', '| 方法 | lr | c/s | JSON 对象语法 | 严格 answer∈A–D | a0 保持 | 正确率 | 首目标 token top1 | 结构损失 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sm in arms:
        a=sm['arm'];e=sm['final'];lines.append(f'| {a["name"]} | {a["lr"]:g} | {a["c_multiplier"]} | {pct(sm["object_syntax_rate"])} | {pct(e["J"])} | {pct(e["a0_match_rate"])} | {pct(e["A"])} | {pct(e["first_target_top1_rate"])} | {e["structure_loss"]:.6f} |')
    lines+=['', '', '',
    '', '',
    '', '',
    '## 5. 方向和幅度必须共同考虑', '', '| 控制来源 | c/s | 严格 schema | 正确率 | 首 token top1 | 首 token NLL | 相对平方扰动 |', '|---|---:|---:|---:|---:|---:|---:|']
    for e in read(root/'strength_probe.json'):lines.append(f'| {e["stage"]} | {e["c_multiplier"]} | {pct(e["J"])} | {pct(e["A"])} | {pct(e["first_top1"])} | {e["first_nll"]:.4f} | {e["relative_perturbation"]:.5f} |')
    lines+=['', '', '',
    '## 6. 扰动、保真及重复生成', '', '| 方法 | 实际差量范数均值 / 最大 | 负向 clamp 比例 | 相对平方扰动 | ΔFVU | L0 相对变化 | 同进程重复 raw token 一致 | 时间 / 显存 |', '|---|---|---:|---:|---:|---:|---:|---|']
    for sm in arms:
        fid=sm['fidelity'];e=sm['final'];lines.append(f'| {sm["arm"]["name"]} | {sm["actual_delta_norm_mean"]:.3f} / {sm["actual_delta_norm_max"]:.3f} | {pct(sm["negative_delta_fraction"])} | {e["relative_perturbation"]:.5f} | '+(f'{fid["delta_FVU"]:+.5f}' if fid else '—')+' | '+(pct(fid['relative_L0_change']) if fid else '—')+f' | {sm["repeat_raw_matches"]}/8 | {sm["elapsed_seconds"]:.1f}s / {sm["peak_gpu_GB"]:.2f}GB |')
    lines+=['', '相对平方扰动在固定目标 teacher-forcing 轨迹上统计，实际差量范数来自自由生成日志。SAE 的名义 c 不保证 |c−z|≤c；表中另列实际范数及负向 clamp，避免把 encoder 放大 z 导致的异常差量误判为小幅控制。FVU/L0 来自原独立保真池，NLL 如有追加见复查表。', '',
    '## 7. 固定终点的旧 validation 复查', '']
    if recheck:
        lines+=['仅对终点训练 J≥75% 的方法，在旧 32 道 validation 上运行固定 step500 与固定 c；不据此重新选超参数。这批题此前已公开使用，只是诊断迁移检查，不是新的确认性测试。', '', '| 方法 | 原规则 J / A / F | 首行解析辅助 J / A / F |', '|---|---|---|']
        for name,m in recheck['methods'].items():
            a=m['original_stop'];b=m['first_line_secondary'];lines.append(f'| {name} | {pct(a["J"])} / {pct(a["A"])} / {pct(a["F"])} | {pct(b["J"])} / {pct(b["A"])} / {pct(b["F"])} |')
        lines+=['', '', '', '']
    else:lines+=['尚无复查结果；不得以 8 题拟合率代替泛化。']
    window_path=root/'activation_window/summary.json'
    if window_path.exists():
        lines+=['', '### 控制位置消融（追加只读诊断）', '', '保持 checkpoint 和 c 不变，只改变开启的生成步。prompt_only 仅预测首 token 时开启；prefix_only 在步骤 0–2 开启；skip_answer_step 仅关闭步骤 3。它们按固定步号定义，不依赖 parser 判断答案位置。', '', '| 模型 / 控制窗口 | 原规则 J / A / F | 首行辅助 J / A / F |', '|---|---|---|']
        for r in read(window_path)['conditions']:
            a=r['original_stop'];b=r['first_line_secondary'];lines.append(f'| {r["model"]} / {r["schedule"]} | {pct(a["J"])} / {pct(a["A"])} / {pct(a["F"])} | {pct(b["J"])} / {pct(b["A"])} / {pct(b["F"])} |')
        lines+=['', '此项进一步复用旧 validation 定位直接干预与前缀传播的影响，不能将窗口选择后的指标当作未见测试。窗口门控若有帮助也只是应用策略，不等于证明单特征持续激活已经与内容完全分离。']
    lines+=['', '## 8. 真实输出', '']
    for name in ['large_fixed_T','free_delta_T','large_fixed_TP','large_SAE_TP','large_fixed_Ta0','large_SAE_full']:
        matches=[a for a in arms if a['arm']['name']==name]
        if not matches:continue
        rows=read(Path(matches[0]['directory'])/'generation_step500.json');chosen=next((r for r in rows if not r['format_valid']),rows[0]);lines.extend([f'### {name}', '', f'题目 `{chosen["sample_id"]}`，gold={chosen["gold_answer"]}，解析答案={chosen["parsed_answer"]}：', '', '```text',chosen['raw_generated_text'],'```',''])
    lines+=['## 9. 已落实的工程修复', '',
    '- 预处理与训练入口现在实际执行 completion/extractability/JSON ceiling gate；失败会阻止正式训练。诊断若明确豁免，必须在配置写 waiver_reason。旧实验数据与结论不重算。',
    '- 新增配置及预处理源码指纹，拒绝配置改变后静默复用旧缓存；没有契约的历史缓存按只读研究产物保留，重新预处理须换新目录。',
    '- λrec、λT 现在实际从配置读取，λP 扩展读取配置；不再出现修改 YAML 但系数仍写死的情况。',
    '- 未支持的方法名会报错，不再把未知名称静默当成完整方法；这并不等于确认性三种子/全对照已实现。',
    '', '',
    '实现文件：behavior_run_guards.py、prepare_behavior_training.py、train_behavior_sae.py；新诊断入口 debug_behavior_sae.py。首行停止目前在诊断入口实现并验证，尚未冒充已接入原训练主流程。', '',
    '## 10. 修改方案', '',
    '1. **协议先固定。** 新版本使用通用“一行答案”要求与内容无关的首个非空行结束规则；在独立 discovery 达到 ≥90% 正常结束、≥80% 可提取后才训练。目标尾部使用同一换行边界，去掉需要额外学习的长结束标记。不加入 JSON 示例或 JSON 格式请求。',
    '2. **将启动、结构、答案分开计量。** 单列首 token/JSON 开头事件的 loss 与 top1，再列后续包装 loss、合法答案质量和原 a0 保持。不能只看十个结构 token 的平均 NLL，也不能删除答案监督后把合法值当成自动成立。',
    '3. **方向和幅度联合校准。** 先在小训练集找到能启动格式的设置，再在 validation 选择最小有效幅度，给真实扰动设置预算。可探索有界可学习 gain；不再把 prompt 尾部 q75 当成适用于所有目标的充分尺度。此条不代表现有 8s 已适合部署。',
    '4. **先验证控制，再要求表示解释。** 首轮不以 R 的 AUROC 作为控制验收，也不强迫关闭控制时的自然 z 大于零。先验证不带 R 的可控性，再把 R 和预热作为独立消融；预热后 encoder 格式梯度消失是需要监控的现象，但不能忽略 decoder 仍能学习。不能给完全相同、没有开关信息的 h 同时贴互相矛盾的自然激活标签。',
    '',
    '6. **约束逐项恢复后再扩规模。** 格式-only 的过拟合是容量检查，不是最终模型。逐项加入 P、rec/sparse、R、δ，监控自由生成 J、a0 保持、A/H、真实扰动和 SAE 保真；若合并组失败，再细分冲突项。',
    '7. **确认性验证仍需新数据。** 仅当训练与未用于调参的验证满足行为/保持预算，才进入原计划的新 test/OOD 和多种子。现有 8 题与旧 32 题都不能被重新命名为确认性证据。', '',
    '']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    return arms
if __name__=='__main__':report(Path('experiment/outputs/sae_behavior_debug/debug_v1'))
