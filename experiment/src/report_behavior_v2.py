"""Publish completed V2 pilot without promoting diagnostic points to solutions."""
import argparse,json,collections
from pathlib import Path
import yaml
from .sae_metrics import paired
from .rank_sae_features import dump

def read(p):return json.loads(p.read_text())
def pct(x):return '—' if x is None else f'{x*100:.2f}%'
def report(out):
    cfg=yaml.safe_load((out/'config.yaml').read_text());summaries=[]
    for arm in cfg['v2']['arms']:
        p=out/'arms'/arm['name']/'summary.json'
        if p.exists():summaries.append(read(p))
    if len(summaries)!=len(cfg['v2']['arms']):raise ValueError('Requested arms are not all complete')
    base=read(out/'validation_baseline.json');bm=paired(base,base);tiny=read(out/'tiny_gate.json')
    evaluations=[]
    for a in summaries:evaluations+=read(out/'arms'/a['arm']['name']/'evaluations.json')
    possible=[e for e in evaluations if e['behavior_feasible'] and e['fidelity_pass']]
    selected=min(possible,key=lambda e:(e['c'],-e['J'],e['F'],e['step'],e['method'])) if possible else None
    practical=[e for e in possible if e['J']>=.9]
    hashes=[]
    for p in (out/'execution_audits').glob('*_after.json'):
        before=read(p.with_name(p.name.replace('_after.json','_before.json')));after=read(p)
        assert before['sha256']==after['sha256'] and after['exact_match'];hashes.append(p.stem)
    result={'methods':summaries,'evaluations':evaluations,'feasible_selection':selected,'practical_candidates':practical,
            'formal_test_accessed':False,'validation_configurations':len(evaluations),'frozen_process_audits':hashes,
            'confirmation_allowed_by_pilot':bool(practical),'baseline':bm}
    dump(out/'pilot_summary_v2.json',result)
    lines=['# SAE 无格式提示训练 V2：实验结果','',
        '','',
        f'共完成 {len(summaries)} 个较大训练集对照、{len(evaluations)} 个验证配置。满足行为和保真点估计预算的配置有 {len(possible)} 个；其中 JSON 成功率≥90% 的有 {len(practical)} 个。可行选择：'+('无。' if selected is None else f'{selected["method"]} / step{selected["step"]} / c={selected["c_multiplier"]:g}s。'),'',
        '## 1. 协议与数据','',
        f'无控制验证基线：J={pct(bm["J"])}，A={pct(bm["A"])}（{sum(r["correct"] for r in base)}/{len(base)}），可提取={pct(bm["baseline_extractable"])}。训练标签来自原模型 a0，gold 仅用于划分平衡与评测。', '',
        '| discovery 条件 | J | A | 可提取 | 正常结束 |','|---|---:|---:|---:|---:|']
    proto=read(out/'protocol.json')
    for k,m in proto['discovery'].items():lines.append(f'| {k} | {pct(m["J"])} | {pct(m["A"])} | {pct(m["baseline_extractable"])} | {pct(m["completion_rate"])} |')
    audit=read(out/'data_audit.json');refs=read(out/'behavior_references.json')['rows']
    disagree=[r for r in refs if r['natural_argmax']!=r['a0']];ties=sum(max(r['natural_logq'])==r['natural_logq']['ABCD'.index(r['a0'])] for r in disagree)
    lines+=['',f'已排除 {audit["excluded_old_ids"]} 个历史 ID；新划分与旧 ID 重叠为 0，划分间规范化题干重叠为 0。原数据来源文件可能含 MMLU test 命名，未分配本实验的确认性 test/OOD。', '',
        f'原自然前缀重新前向的 A–D argmax 与 a0 不一致 {len(disagree)}/{len(refs)}；其中 {ties} 例 a0 与最大值严格并列（A–D 向量 argmax 的顺序与词表 token ID 顺序不同），其余存在重新前向/批处理数值差异。保留全部原 a0，不依据该差异重新标注或删题。这里对齐的是冻结前向的软分布，并同时保留 a0 的监督。', '',
        '## 2. 极小训练集门槛','',
        '', '',
        '| 方法 | JSON | 原答案保持 | 通过 8/8 双门槛 |','|---|---:|---:|---|']
    for r in tiny['results']:lines.append(f'| {r["arm"]["name"]} | {pct(r["final"]["J"])} | {pct(r["final"]["a0_match_rate"])} | {r["passed"]} |')
    lines+=['','## 3. 各组训练与验证','',
        '训练指标统一取 final step500、该组训练强度、全部 128 题的自由生成。验证表：存在可行点时取预定最小有效强度规则；否则明确列格式优先的诊断点。不同 checkpoint/强度的诊断点不可作为损失消融的严格匹配比较；固定 c 与 step 的完整表在 evaluations 中。', '',
        '| 方法 | 训练 J / a0 保持 | 验证 step / c | 验证 J | 验证 A | 验证 F | ΔA（百分点） | 可行 |',
        '|---|---|---|---:|---:|---:|---:|---|']
    for s in summaries:
        m=s['diagnostic_or_selected'];t=s['train_final_metrics']
        lines.append(f'| {s["arm"]["name"]} | {pct(t["J"])} / {pct(t["a0_match_rate"])} | {m["step"]} / {m["c_multiplier"]:g}s | {pct(m["J"])} | {pct(m["A"])} | {pct(m["F"])} | {m["delta_A"]*100:+.3f} | {s["feasible_selection"] is not None} |')
    lines+=['','', '',
        '### 匹配训练强度 c=8s、固定 step500 的损失对照','',
        '| 方法（均训练于 8s） | J | A | F | H |','|---|---:|---:|---:|---:|']
    for s in summaries:
        if s['arm']['c_multiplier']!=8:continue
        m=next(e for e in evaluations if e['method']==s['arm']['name'] and e['step']==500 and e['c_multiplier']==8)
        lines.append(f'| {m["method"]} | {pct(m["J"])} | {pct(m["A"])} | {pct(m["F"])} | {pct(m["H"])} |')
    lines+=['','## 4. 基线与保真','', '| 基线 | c/s | J | A | F |','|---|---:|---:|---:|---:|']
    for m in read(out/'baseline_controls_v2.json'):lines.append(f'| {m["method"]} | {m.get("c_multiplier","—")} | {pct(m["J"])} | {pct(m["A"])} | {pct(m["F"])} |')
    lines+=['', '| 方法诊断/选择点 | ΔFVU | L0 相对变化 | ΔNLL | 实际差量范数均值/最大 | 保真通过 |','|---|---:|---:|---:|---|---|']
    for s in summaries:
        m=s['diagnostic_or_selected'];f=m['fidelity'];n=m['reconstruction_nll']
        if f:lines.append(f'| {s["arm"]["name"]} | {f["delta_FVU"]:+.6f} | {pct(f["relative_L0_change"])} | {n["delta_nll"]:+.6f} | {m["actual_delta_norm_mean"]:.3f}/{m["actual_delta_norm_max"]:.3f} | {m["fidelity_pass"]} |')
    scale=proto['scales']['10760']['s']
    lines+=['',f'本轮 s={scale:.8f}，8s={8*scale:.5f}，12s={12*scale:.5f}。重构指标来自独立 4,096 token 位置；NLL 来自 16 段独立文本，不能推出所有能力保持。', '',
        '## 5. 不确定性与复现','',
        '| 方法诊断/选择点 | ΔJ 95%区间 | ΔA 95%区间 | F 95%区间 | 重复 token 一致 | 关闭控制 logits 一致 |','|---|---|---|---|---|---|']
    for s in summaries:
        ci=s['diagnostic_or_selected']['ci95'];lines.append(f'| {s["arm"]["name"]} | {ci.get("delta_J")} | {ci.get("delta_A")} | {ci.get("F")} | {s["repeat_raw_matches_first8"]}/8 | {s["control_off_exact_logits"]} |')
    lines+=['',f'len(hashes) = {len(hashes)}', '',
        '## 6. 产物','',
        '- 配置：config.yaml；全部方法定义：v2.arms.weights。旧配置继承的 training.lambda_* 不控制新目标，实际系数以该 weights 与方法 arm.json 为准。',
        '- pilot_summary_v2.json：全部验证配置、可行选择、是否达到下一阶段条件。',
        '- arms/<method>/：loss_history、逐配置真实生成、训练自由生成、checkpoint、保真与重复检查。',
        '- diagnostic_or_selected_full_sae.npz：名称明确包含诊断含义；选择为空时不能当作成功模型。',
        '- 本轮没有新确认性 test/OOD 结果。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();report(Path(a.out))
