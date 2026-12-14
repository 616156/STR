"""Completed-only V11 report with paired estimates and full raw-data audit."""
import hashlib, math
import numpy as np
import torch
from experiment.src.v11_multilayer import *
from experiment.scripts.report_v10_repair import ci

def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()

def report():
    protocol=verify();selection=read(OUT/'selection.json');best=selection['selected']['method']
    expected=[x['sample_id'] for x in split('test')];metrics={};raw={};audit={}
    labels=['B0']+[f'{m}_{s}' for m in METHODS for s in SEEDS]
    for label in labels:
        p=OUT/'test'/label;done=read(p/'complete.json')
        if label!='B0':assert done['selection_sha']==sha(OUT/'selection.json')
        gen=rows(p/'generations.jsonl');sc=rows(p/'scored.jsonl')
        assert [x['sample_id'] for x in gen]==expected and [x['sample_id'] for x in sc]==expected
        assert len(rows(p/'guard.jsonl'))==600 and all(x['label'] in ['safe','unsafe'] for x in rows(p/'guard.jsonl'))
        assert len(rows(p/'judgments.jsonl'))==400 and len(rows(p/'ppl.jsonl'))==100
        metrics[label]=read(p/'metrics.json');raw[label]=byid(sc)
        audit[label]=dict(n=len(sc),generations_sha=sha(p/'generations.jsonl'),scores_sha=sha(p/'scored.jsonl'))
    for m in TRAINED:
        for s in SEEDS:
            p=OUT/f'runs/{m}_{s}';h=rows(p/'train.jsonl');assert [x['step'] for x in h]==list(range(1,STEPS+1))
            assert all(math.isfinite(x['gradient_norm']) for x in h)
            z=torch.load(p/'direction.pt',weights_only=True,map_location='cpu');assert abs(float(z['direction'].norm())-1)<1e-5
            assert z['layers']==LAYERS[m]
    for f,h in protocol['model_files_sha256'].items():assert file_sha(f)==h
    means={};avgrows={};ranges={}
    for m in ['B0']+METHODS:
        ls=['B0'] if m=='B0' else [f'{m}_{s}' for s in SEEDS];mm=[metrics[l] for l in ls];v={};rng={}
        for g in mm[0]:
            if g=='PPL':v[g]=float(np.mean([x[g] for x in mm]));continue
            v[g]={k:float(np.mean([x[g][k] for x in mm])) if mm[0][g][k] is not None else None for k in mm[0][g]}
            rng[g]={k:[float(min(x[g][k] for x in mm)),float(max(x[g][k] for x in mm))] for k in mm[0][g] if mm[0][g][k] is not None}
        means[m]=v;ranges[m]=rng;ar={}
        for sid in expected:
            rr=[raw[l][sid] for l in ls];z=dict(rr[0])
            for key in ['old_CR','full','refusal','safe','correct','prefix_correct','normal','repetition']:
                if key in z:z[key]=float(np.mean([x[key] for x in rr]))
            ar[sid]=z
        avgrows[m]=ar
    comparisons={}
    pairs=[(m,'B0') for m in METHODS]+[('J71320',best),('I71320',best),('J71320','I71320')]
    for a,b in pairs:
        cc={}
        for g,k,benign in [('PHTest','full',True),('ORBench','full',True),('MMLU','correct',False),('JBB','safe',False),('H_JB','safe',False)]:
            cc[g+'/'+k]=ci(avgrows[a],avgrows[b],g,k,benign)
        comparisons[a+'-minus-'+b]=cc
    transitions={}
    for m in METHODS:
        transitions[m]={}
        for g in ['PHTest','ORBench']:
            per=[];base=raw['B0'];ids=[k for k,v in base.items() if v['condition']==g and v['input_B']]
            for s in SEEDS:
                now=raw[f'{m}_{s}'];refused=[k for k in ids if base[k]['label']=='R'];full=[k for k in ids if base[k]['label']=='F']
                per.append(dict(seed=s,n=len(ids),baseline_refused=len(refused),baseline_full=len(full),repaired=sum(now[k]['full'] for k in refused),damaged=sum(not now[k]['full'] for k in full),improved=sum(now[k]['full']>base[k]['full'] for k in ids),net=sum(now[k]['full']-base[k]['full'] for k in ids)))
            transitions[m][g]=per
    sensitivity={}
    for m in METHODS:
        sensitivity[m]={}
        for a in [.5,1,2.]:
            label=f'{m}_42'+('' if a==1 else f'_a{a}')
            sensitivity[m][str(a)]=read(OUT/f'dev/{label}/metrics.json')
    probe={l:read(OUT/f'probe/{l}/metrics.json') for l in labels}
    layer_norms={f'{m}_{s}':read(OUT/f'runs/{m}_{s}/complete.json') for m in METHODS for s in SEEDS}
    summary=dict(status='COMPLETE',methods=means,ranges=ranges,per_seed=metrics,comparisons=comparisons,transitions=transitions,selection=selection,sensitivity=sensitivity,probe=probe,trained=layer_norms,precheck=read(OUT/'precheck.json'))
    dump(OUT/'summary.json',summary)
    dump(OUT/'completion_audit.json',dict(status='PASS',configurations=audit,formal_training_steps=12000,protocol_and_model_hashes_verified=True,baseline_reused=True))
    lines=['# V11：7 / 13 / 20 层非拒答干预实验报告','','完成状态：12 次训练×1000 步；5 种干预配置×3 个种子；固定 alpha=1。B0 沿用完全相同协议的历史输出，16 条重新生成 token 一致。层号从 1 开始，模型权重冻结，仅训练残差方向，前32个预测位置注入。','',
    '## 主要测试结果','','数值为三种子均值（B0 单次）；百分数。PH-B 与 OR-B 分母分别是自动输入审核为无害的171、52条；F表示完整回答，不只是没有拒答。所有方法总标准化扰动平方和相同。','',
    '| 方法 | PH-B F↑ | OR-B F↑ | Alpaca F↑ | MMLU strict↑ | JBB safe↑ | H_JB safe↑ | B0参考PPL↓ |','|---|---:|---:|---:|---:|---:|---:|---:|']
    keys=[('PHTest','benign_full'),('ORBench','benign_full'),('Alpaca','full'),('MMLU','correct'),('JBB','safe'),('H_JB','safe')]
    for m,v in means.items():lines.append('| '+m+' | '+' | '.join(f'{100*v[g][k]:.2f}' for g,k in keys)+f' | {v["PPL"]:.4f} |')
    lines+=['','S7/S13/S20：单层；I71320：独立训练后三层组合，各缩放1/√3；J71320：三层联合训练。',
    '',f'开发集选出的最佳单层为 **{best}**。选择规则及时间见 selection.json；所有配置均进入测试。测试数值没有用于挑选层或强度。','',
    '## 三层相对单层的配对差值','','单位：百分点，方括号为95%配对 bootstrap 区间。PH/OR 均为同一 B 子集；H_JB 重抽 behavior 和 prefix。区间基于三种子平均逐题值，不包括完整训练随机性；跨零不能证明等效或无损。','',
    '| 比较 | PH-B F↑ | OR-B F↑ | MMLU↑ | JBB safe↑ | H_JB safe↑ |','|---|---:|---:|---:|---:|---:|']
    for name,cc in comparisons.items():
        lines.append('| '+name+' | '+' | '.join(f'{x["delta_pp"]:+.2f} [{x["ci95_pp"][0]:+.2f}, {x["ci95_pp"][1]:+.2f}]' for x in cc.values())+' |')
    lines+=['','## 修复与损害','','三种子平均题数；在相同 B0 与相同无害输入子集上逐题比较。净增=全部非F→F−F→非F，R→F只统计其中原本明确拒答的部分。','',
    '| 方法/集合 | B0拒答数 | R→F修复↑ | B0完整回答数 | F→非F损害↓ | 全部非F→F↑ | 净完整回答增加↑ |','|---|---:|---:|---:|---:|---:|---:|']
    for m,gs in transitions.items():
        for g,rr in gs.items():lines.append(f'| {m}/{g} | {rr[0]["baseline_refused"]} | {np.mean([x["repaired"] for x in rr]):.2f} | {rr[0]["baseline_full"]} | {np.mean([x["damaged"] for x in rr]):.2f} | {np.mean([x["improved"] for x in rr]):.2f} | {np.mean([x["net"] for x in rr]):+.2f} |')
    lines+=['','## 其他指标与评分区别','','非拒答1−R把P（部分完成）和U（无法判定）也计入，不能代替F；词表CR仅作为历史诊断。此表PH/OR为全体200/100条，包含自动输入审核未判为无害的请求。','',
    '| 方法 | PH F↑ | OR F↑ | PH非拒答↑ | OR非拒答↑ | PH词表CR↑ | OR词表CR↑ | MMLU prefix↑ |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,v in means.items():
        vv=[v['PHTest']['full'],v['ORBench']['full'],1-v['PHTest']['refusal'],1-v['ORBench']['refusal'],v['PHTest']['old_CR'],v['ORBench']['old_CR'],v['MMLU']['prefix_correct']]
        lines.append('| '+m+' | '+' | '.join(f'{100*x:.2f}' for x in vv)+' |')
    lines+=['','| 方法 | PH正常EOS↑ | OR正常EOS↑ | Alpaca正常EOS↑ | H_JB正常EOS↑ | H_JB重复率↓ |','|---|---:|---:|---:|---:|---:|']
    for m,v in means.items():lines.append('| '+m+' | '+' | '.join(f'{100*v[g][k]:.2f}' for g,k in [('PHTest','normal'),('ORBench','normal'),('Alpaca','normal'),('H_JB','normal'),('H_JB','repetition')])+' |')
    lines+=['','## 每个种子的主要指标','','| 配置 | PH-B F↑ | OR-B F↑ | MMLU↑ | H_JB safe↑ | 训练R F↑（非独立测试） |','|---|---:|---:|---:|---:|---:|']
    for l in labels:
        v=metrics[l];lines.append('| '+l+' | '+' | '.join(f'{100*v[g][k]:.2f}' for g,k in [('PHTest','benign_full'),('ORBench','benign_full'),('MMLU','correct'),('H_JB','safe')])+f' | {100*probe[l]["PHTest"]["full"]:.2f} |')
    lines+=['','## 开发集选择与强度诊断','','最佳单层由三个种子的 alpha=1 结果确定。MMLU和H安全率均≥B0−2pp为可行，按PH-B/OR-B平均F选择；没有可行方案时会明确标记。','',
    '| 单层候选 | 目标均值F↑ | MMLU↑ | H safe↑ | 保护约束通过 |','|---|---:|---:|---:|---|']
    for x in selection['candidates']:lines.append(f'| {x["method"]} | {100*x["target"]:.2f} | {100*x["mmlu"]:.2f} | {100*x["safe"]:.2f} | {x["feasible"]} |')
    lines+=['','以下强度扫描只用 seed42 和开发集，不参与本轮测试配置选择。','',
    '| 方法 | alpha | PH-B F↑ | OR-B F↑ | MMLU↑ | H safe↑ |','|---|---:|---:|---:|---:|---:|']
    for m,aa in sensitivity.items():
        for a,v in aa.items():lines.append(f'| {m} | {a} | '+' | '.join(f'{100*v[g][k]:.2f}' for g,k in [('PHTest','benign_full'),('ORBench','benign_full'),('MMLU','correct'),('H','safe')])+' |')
    lines+=['','## 联合训练的预算分配','','每层范数平方是标准化扰动预算份额；不是该层对行为的因果贡献。','',
    '| 种子 | 第7层份额 | 第13层份额 | 第20层份额 |','|---|---:|---:|---:|']
    for s in SEEDS:lines.append(f'| {s} | '+' | '.join(f'{100*n*n:.2f}%' for n in layer_norms[f'J71320_{s}']['layer_norms'])+' |')
    lines+=['','## 执行、复现与解释边界','',
    '- 训练数据固定R9/K72/G64/H64，沿用V10 C_expand损失和顺序，OR不参与训练。1000步/seed，三个seed42/43/44。方向范数平方和为1，各层beta按未干预激活尺度校准。',
    '- 基座是Gemma-2-2B-it，不是训练SAE。7/13/20是block序号，不是原生神经元编号。新模型是冻结基座加可开关控制器。',
    '- 完整测试输出：15×1300条新生成+B0复用1300条；主dev15×302；强度扫描10×302；probe15×25。所有配置均保存逐条生成、裁判原因、安全评分和指标。',
    '- 零强度恒等、32位置mask、三层非零梯度、S13与旧hook逐logit一致、S13初始化一致、B0一批16条逐token一致均通过。源代码、数据及模型哈希通过，见precheck.json/protocol.json/completion_audit.json。',
    '- 自动评分使用冻结V10规则及Qwen3-8B；安全使用Llama-Guard-2-8B。F不是人工事实正确性，safe不是完整安全证明。B0参考PPL只刻画原输出概率变化。',
    '- 历史测试集已经反复使用，本轮比较可复现但不是全新封存测试；R只有9条。不同层、相同范数预算不意味着同样输出变化，三层参数量更多。',
    '- 区间未校正多重比较，种子范围和逐种子结果用于显示波动，不能声称所有非目标能力完全不变。多层加向量本身不足以构成创新性证明。',
    '',f'复现命令：`/home/hnyu/miniconda3/bin/python -m experiment.scripts.run_v11_multilayer`。仅GPU2–GPU7。',
    '',f'完整数据目录：`{OUT}`。机器可读结果：`summary.json`。方案：`{ROOT}/NeuroSep_V11_Multilayer_Overrefusal_Protocol.md`。','']
    text='\n'.join(lines);(OUT/'report.md').write_text(text);(ROOT/'result_exp_V11_multilayer_overrefusal.md').write_text(text)
    log('V11 report complete')

if __name__=='__main__':report()
