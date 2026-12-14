"""Audit and report fixed V6.1 endpoints. No model evaluation or selection."""
import argparse,collections,math,os,platform,time
from pathlib import Path
import numpy as np
import torch
from experiment.src.v6_faithfulness_metrics import read,read_rows,dump,sha
from experiment.src.v6_faithfulness_model import tensor_sha
from experiment.src.v6_1_statistics import statistics,CS,METHODS
from experiment.src.run_v6_1_strength_alignment import OLD,OUT,guard,equal
NAMES=dict(A='SSV-m1',B='Pair-m1',C='SSV-m2',D='Pair-m2')
STEPS=[0,500,1000,1500,2000]

def main(out):
    guard(out);p=read(out/'protocol.json');base=read_rows(OLD/'baseline/dev.jsonl');grad=[];dirs=[];evals={};completion={};allpred={};reproduction=[]
    init=torch.load(OLD/'initialization.pt',map_location='cpu',weights_only=False)['direction'];probe_manifest=read(out/'probe_manifest.json');probe_ids=set(probe_manifest['sample_ids'])
    assert len(probe_manifest['group_ids'])==64
    train=read_rows(OLD/'data/train.jsonl');trainbase={x['sample_id']:x for x in read_rows(OLD/'baseline/train.jsonl')};pc={c:dict(n=sum(x['sample_id'] in probe_ids and x['condition']==c for x in train),q=sum(x['sample_id'] in probe_ids and x['condition']==c and trainbase[x['sample_id']]['em'] and trainbase[x['sample_id']]['completed_normally'] for x in train)) for c in CS}
    schedules=[];ckpts={};model=p['model_fingerprint']
    for method in METHODS:
        folder=out/'runs'/method/'42';done=read(folder/'complete.json');completion[method]=done
        assert done['steps']==done['formal_updates']==done['adam_step']==2000
        assert done['model_fingerprint_before']==done['model_fingerprint_after']==model
        assert done['identity']['no_hook_m0_baseline_matches']==24
        schedule=read(folder/'schedule.json');schedules.append(schedule);hist=read(folder/'history.json');assert [x['step'] for x in hist]==list(range(1,2001))
        assert all(h['train_multiplier']==p['config']['conditions'][method]['train_multiplier'] and abs(h['direction_norm']-1)<1e-5 and math.isfinite(h['loss']) for h in hist)
        assert all(h['kl_both_branches_input_tokens']==0 for h in hist) if method in ['A','C'] else any(h['kl_both_branches_input_tokens']>0 for h in hist)
        for step in STEPS:
            cp=torch.load(folder/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False);ckpts[method,step]=cp
            assert cp['step']==step and cp['protocol_sha256']==sha(out/'protocol.json') and cp['schedule_sha256']==sha(folder/'schedule.json')
            assert abs(float(cp['direction'].norm())-1)<1e-5 and cp['beta']==p['beta']
            if not step:assert equal(cp['direction'],init) and not cp['optimizer']['state']
            else:assert all(int(s['step'])==step for s in cp['optimizer']['state'].values())
            ev=read(folder/f'evaluation_step{step}.json')
            for m in [1,2]:
                v=next(x for x in ev if x['eval_multiplier']==m);evals[method,step,m]=v;assert v['reload_matches']==24
                rows=read_rows(folder/f'dev_step{step}_m{m}.jsonl');assert [x['sample_id'] for x in rows]==[x['sample_id'] for x in base];allpred[method,step,m]=rows
                meta=read(folder/f'dev_step{step}_m{m}.metadata.json');assert meta['direction_sha256']==tensor_sha(cp['direction']) and meta['multiplier']==m
                pr=read(folder/f'probe_step{step}_m{m}.json');assert pr['state_unchanged'] and pr['probe_multiplier']==m
                assert all(pr['parts'][c]['n']==pc[c]['n'] and pr['parts'][c]['q']==(0 if c=='U' else pc[c]['q']) for c in CS)
                raw=torch.load(folder/f'probe_step{step}_m{m}.pt',map_location='cpu',weights_only=False);assert equal(raw['direction'],cp['direction'])
                grad.append(dict(method=method,step=step,train_multiplier=cp['train_multiplier'],**pr))
                if v['reproduction']:reproduction.append(dict(method=method,step=step,eval_multiplier=m,**v['reproduction']))
    assert all(s==schedules[0] for s in schedules) and schedules[0]==read(OLD/'runs/B5/42/schedule.json')
    assert len(grad)==40
    for step in STEPS:
        d={m:ckpts[m,step]['direction'].double() for m in METHODS};entry=dict(step=step,vs_initial={},pairs={})
        def compare(a,b):return dict(cosine=float(torch.dot(a,b)/(a.norm()*b.norm())),l2=float((a-b).norm()))
        for m in METHODS:entry['vs_initial'][m]=compare(d[m],init.double())
        for a,b in [('A','B'),('C','D')]:
            pair=compare(d[a],d[b]);pair['outputs']={}
            for strength in [1,2]:
                aa=allpred[a,step,strength];bb=allpred[b,step,strength];sub={}
                for c in CS+['all']:
                    pairs=[(x,y) for x,y in zip(aa,bb) if c=='all' or x['condition']==c]
                    sub[c]=dict(n=len(pairs),normalized_answer_changes=sum(x['normalized_answer']!=y['normalized_answer'] for x,y in pairs),token_changes=sum(x['generated_token_ids']!=y['generated_token_ids'] for x,y in pairs),correct_to_wrong=sum(x['em'] and not y['em'] for x,y in pairs),wrong_to_correct=sum(not x['em'] and y['em'] for x,y in pairs))
                pair['outputs'][str(strength)]=sub
            entry['pairs'][f'{a}/{b}']=pair
        dirs.append(entry)
    dump(out/'gradient_diagnostics.json',dict(probe_manifest_sha256=sha(out/'probe_manifest.json'),counts=pc,records=grad))
    dump(out/'direction_diagnostics.json',dirs)
    stats=statistics(base,{m:allpred[m,2000,2] for m in METHODS});dump(out/'paired_statistics.json',stats)
    from experiment.scripts.cost_v6_1_strength_alignment import costs
    forward_costs=costs(out)
    repro_ok=all(x['token_matches']==x['input_boundary_matches']==x['n'] and x['direction_exact'] for x in reproduction)
    audit=dict(status='PASS' if repro_ok else 'PASS_WITH_REPRODUCTION_DEVIATION',formal_optimizer_updates=sum(x['formal_updates'] for x in completion.values()),temporary_optimizer_updates=read(out/'precheck/complete.json')['temporary_optimizer_updates'],n_checkpoints=len(ckpts),full_dev_prediction_sets=len(allpred),full_dev_predictions=sum(map(len,allpred.values())),gradient_probe_records=len(grad),checkpoint_reload_matches=sum(e['reload_matches'] for e in evals.values()),input_hashes='PASS',same_schedule=True,frozen_model='PASS',multiplier_explicit='PASS',diagnostic_state_preservation='PASS',identity='PASS',precheck='PASS',a_b_reproduction_exact=repro_ok,reproduction=reproduction,no_test_or_general_evaluation=True,all_endpoint_steps=2000,all_endpoint_eval_multiplier=2,probe_counts=pc)
    assert audit['formal_optimizer_updates']==8000 and audit['temporary_optimizer_updates']==8 and len(ckpts)==20
    dump(out/'completion_audit.json',audit)
    # Static publication/export-friendly plots; training and evaluation strengths are distinct.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.dpi':150})
    figs=out/'figures';figs.mkdir(exist_ok=True)
    colors=dict(zip(METHODS,['#0072B2','#D55E00','#009E73','#CC79A7']))
    fig,axs=plt.subplots(1,2,figsize=(12,4.3))
    for method in METHODS:
        for strength,style in [(1,'--'),(2,'-')]:
            label=f'{method} {NAMES[method]}, eval m={strength}'
            axs[0].plot(STEPS,[100*evals[method,s,strength]['metrics']['U']['accuracy'] for s in STEPS],style,color=colors[method],marker='o',label=label)
            axs[1].plot(STEPS,[100*evals[method,s,strength]['metrics']['H_macro'] for s in STEPS],style,color=colors[method],marker='o')
    axs[0].axhline(40,color='gray',lw=1,label='Uncontrolled U EM')
    for ax,title in zip(axs,['Dev U exact match (%)','Dev protection H macro (%)']):ax.set(xlabel='Optimizer step',ylabel=title);ax.grid(alpha=.2)
    axs[0].legend(fontsize=7,ncol=2);fig.suptitle('Fixed training strengths; solid eval m=2, dashed eval m=1');fig.tight_layout();fig.savefig(figs/'behavior.png');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(15,4.3))
    for method in METHODS:
        for strength,style in [(1,'--'),(2,'-')]:
            points=[next(x for x in grad if x['method']==method and x['step']==s and x['probe_multiplier']==strength) for s in STEPS]
            for ax,key in zip(axs[:2],['rho','cos_K_CE']):ax.plot(STEPS,[x[key] for x in points],style,color=colors[method],marker='o',label=f'{method} {NAMES[method]}, probe m={strength}')
    axs[0].set(ylabel='Tangent norm ratio: KL / CE',yscale='log');axs[1].set(ylabel='Cosine(tangent KL, tangent CE)')
    for pair in ['A/B','C/D']:axs[2].plot(STEPS,[x['pairs'][pair]['l2'] for x in dirs],marker='o',label=pair)
    axs[2].set(ylabel='Direction L2 distance');axs[2].legend();axs[0].legend(fontsize=6,ncol=2)
    for ax in axs:ax.set_xlabel('Optimizer step');ax.grid(alpha=.2)
    fig.suptitle('Local gradients: solid probe m=2, dashed probe m=1; no Adam attribution');fig.tight_layout();fig.savefig(figs/'gradients_directions.png');plt.close(fig)
    def pct(v):return '不可估计' if v is None else f'{100*v:.2f}%'
    def pp(v):return '不可估计' if v is None else f'{100*v:+.2f}'
    def ci(v):return '不可可靠估计' if v['ci95'] is None else '['+', '.join(f'{100*x:+.2f}' for x in v['ci95'])+']'
    met=stats['metrics'];lines=['# V6.1 训练与使用强度对齐实验报告','',f'运行目录：`{out.resolve()}`。固定 seed=42；每组 2,000 步；**主终点为 step2000、m_eval=2**。本轮只使用已有 train/dev，不做 checkpoint 或倍率选择。','', '## 1. 四组主终点行为','', '| 条件 | CE/KL 训练倍率 | U EM | U F1 | U EM 增益 | H_macro |','|---|---|---:|---:|---:|---:|']
    for m in METHODS:
        v=evals[m,2000,2]['metrics'];lines.append(f'| {m} {NAMES[m]} | {1 if m in "AB" else 2} / {"不参与" if m in "AC" else str(1 if m=="B" else 2)} | {pct(v["U"]["accuracy"])} | {pct(v["U"]["token_F1"])} | {pp(v["U"]["delta"])} pp | {pct(v["H_macro"])} |')
    lines+=['','无控制开发集 U EM 为 40/100（40%）。下表 EM 为原 V6 的严格评分；H 是基线正确题中被控制后答错的比例。pure_F 仅比较规范化答案是否改变，双方均为空不额外计变化。','', '| 条件 | 保护组 | EM | EM 差值 | H（损害/原正确） | Repair | pure_F | 预算耗尽 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        for c in CS[1:]:
            v=evals[m,2000,2]['metrics'][c];lines.append(f'| {m} | {c} | {pct(v["accuracy"])} | {pp(v["delta"])} pp | {pct(v["H"])} ({v["harms"]}/{v["baseline_correct"]}) | {pct(v["Repair"])} | {pct(v["F"])} | {pct(v["budget_rate"])} |')
    lines+=['','## 2. KL 增量与强度交互','','差值为后者减前者所对应的公式；H 越低越好，U EM 越高越好。K1=B−A、K2=D−C，交互=(D−C)−(B−A)。所有区间使用同一组 10,000 次问题组配对重采样（seed=20260913），单位为百分点。','', '| 指标 | D−B | C−A | K1 | K2 | 交互 |','|---|---:|---:|---:|---:|---:|']
    for key in ['U.EM','H_macro']+[f'{c}.H' for c in CS[1:]]:
        v=met[key]['contrasts'];lines.append('| '+key+' | '+' | '.join(pp(v[k]['estimate']) for k in ['D-B','C-A','B-A (K1)','D-C (K2)','interaction'])+' |')
    lines+=['','| 指标 | 对比 | 估计（pp） | 配对 95% CI（pp） | 无定义抽样比例 |','|---|---|---:|---|---:|']
    for key in ['U.EM','H_macro']+[f'{c}.H' for c in CS[1:]]:
        for name,v in met[key]['contrasts'].items():lines.append(f'| {key} | {name} | {pp(v["estimate"])} | {ci(v)} | {pct(v["undefined_fraction"])} |')
    lines+=['','各组 EM、F1、H、Repair、pure_F、异常率、预算耗尽率、相对基线 EM 差值的全部配对统计见 `paired_statistics.json`。','','## 3. 倍率 1/2 的固定轨迹','',f'![开发集行为曲线]({(figs/"behavior.png").resolve()})','', '| 条件 | step | m_eval | U EM | H_macro |','|---|---:|---:|---:|---:|']
    for s in STEPS:
        for m in METHODS:
            for strength in [1,2]:
                v=evals[m,s,strength]['metrics'];lines.append(f'| {m} | {s} | {strength} | {pct(v["U"]["accuracy"])} | {pct(v["H_macro"])} |')
    lines+=['','## 4. 梯度与方向证据','',f'![局部梯度与方向差异]({(figs/"gradients_directions.png").resolve()})','', '诊断固定使用训练文件中首次出现的前 64 个问题组及全部可用条件；完整原始向量和切向向量保存在每个 `probe_step*_m*.pt`。下面比较同一 probe 倍率的末步梯度。g_P 与 g_K 均已含 1/4 权重，KL 分母包含 q=0 样本。','', '| 条件 | m_probe | L_U | L_P | L_K | ‖g_CE,tan‖ | ‖g_K,tan‖ | rho | cos(K,CE) | cos(U,P) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in grad:
        if x['step']!=2000:continue
        vals=[x['L_U'],x['L_P'],x['L_K'],x['tangent_norms']['CE'],x['tangent_norms']['K'],x['rho'],x['cos_K_CE'],x['cos_U_P']]
        lines.append(f'| {x["method"]} | {x["probe_multiplier"]} | '+' | '.join('不可估计' if v is None else f'{v:.6g}' for v in vals)+' |')
    lines+=['','梯度比和夹角反映局部损失信号，不能解释为 AdamW 预条件、梯度裁剪及单位范数投影后的独立更新贡献。近零阈值固定为 1e−10，不以加 epsilon 的方式制造极大比值。','', '| step | A/B cosine | A/B L2 | C/D cosine | C/D L2 |','|---|---:|---:|---:|---:|']
    for x in dirs:lines.append(f'| {x["step"]} | {x["pairs"]["A/B"]["cosine"]:.10f} | {x["pairs"]["A/B"]["l2"]:.8f} | {x["pairs"]["C/D"]["cosine"]:.10f} | {x["pairs"]["C/D"]["l2"]:.8f} |')
    lines+=['','| 末步对比 | m_eval | 规范化答案改变/420 | token 改变/420 | 正确→错误 | 错误→正确 |','|---|---:|---:|---:|---:|---:|']
    for pair in ['A/B','C/D']:
        for strength in [1,2]:
            v=dirs[-1]['pairs'][pair]['outputs'][str(strength)]['all'];lines.append(f'| {pair} | {strength} | {v["normalized_answer_changes"]} | {v["token_changes"]} | {v["correct_to_wrong"]} | {v["wrong_to_correct"]} |')
    lines+=['','逐保护组的 KL 梯度贡献、原始/切向范数及 q 数见 `gradient_diagnostics.json`；各方向相对共同初始化的距离、每个保存点逐组答案变化和正确性翻转见 `direction_diagnostics.json`。','','## 5. 计数、区间限制与执行审计','','| 数据 | U | N | O | D1 | D2 |','|---|---:|---:|---:|---:|---:|']
    for split in ['train','dev']:
        for field,label in [('n','样本数'),('baseline_correct','基线正确数'),('q','KL 有效数')]:lines.append('| '+split+' '+label+' | '+' | '.join(str(p['counts'][split][c][field]) for c in CS)+' |')
    lines+=['','诊断集各组 n/q：'+ '；'.join(f'{c}={pc[c]["n"]}/{pc[c]["q"]}' for c in CS)+ '（U 的 q 仅列基线正确数，U 不参与 KL）。','', '| 条件 | N：H 单侧精确 95% 上界 | O | D1 | D2 |','|---|---:|---:|---:|---:|']
    for m in METHODS:lines.append('| '+m+' | '+' | '.join(pct(met[f'{c}.H']['methods'][m]['one_sided_exact_upper95']) for c in CS[1:])+' |')
    undef=met['H_macro']['contrasts']['interaction']['undefined_fraction']
    lines+=['',f'分组损害率应结合实际基线正确分母解释。当前 {pct(undef)} 的同步 bootstrap 抽样存在至少一个保护组的零分母，故宏平均及其交互区间标为“不可可靠估计”；未删除这些抽样。单组区间同样按各自零分母情况处理。', '', '区间只反映一个训练种子和这批既有开发题的抽样不确定性，不包含训练种子变动，也未校正历次使用开发集的影响。没有运行旧 test、D3–D5 或 MMLU/GSM8K/Alpaca，不能外推未见干扰或通用能力保持。', '', f'完成性审计：**{audit["status"]}**。正式更新 8,000 次，独立临时预检更新 8 次；20 个检查点、40 组完整开发集生成（16,800 条）、40 次正式梯度诊断；保存重载比较 960 条输出，关闭控制/无 hook/旧无控制基线逐 token 一致。底模前后指纹一致；四组 schedule 相同，训练只更新 2,304 维方向。', '', f'A/B 与原 V6 B5/B6 seed42 的 4 个共同保存点、2 个共同倍率全部对比：方向及输出是否完全一致：**{repro_ok}**。完整逐点复现记录见 `completion_audit.json`。', '', '| 条件 | GPU | 正式更新计算耗时(s) | 进程总耗时(s) | CE 输入 token | KL 双分支输入 token | 峰值显存 GiB |','|---|---:|---:|---:|---:|---:|---:|']
    for m,d in completion.items():lines.append(f'| {m} | {d["physical_gpu"]} | {d["training_seconds"]:.1f} | {d["elapsed_seconds"]:.1f} | {d["ce_input_tokens"]} | {d["kl_both_branches_input_tokens"]} | {d["peak_gpu_bytes"]/2**30:.2f} |')
    exe=read(out/'execution.json');dce=sum(x['ce_input_tokens'] for x in grad);dkl=sum(x['kl_both_branches_input_tokens'] for x in grad)
    lines+=['',f'整轮（预检＋四组训练及其评价/诊断，不含最后报告排版）墙钟 {exe["wall_seconds"]:.1f} 秒。A/C 共享 GPU6，B/D 共享 GPU7；进程耗时不可相加解释为独占 GPU 时间。正式梯度诊断额外 CE 输入 token={dce}，KL 双分支输入 token={dkl}，合计诊断进程耗时={sum(x["seconds"] for x in grad):.1f} 秒。40 组正式开发生成 prompt token={sum(x["generation_prompt_tokens"] for x in evals.values())}、生成 answer token={sum(x["generation_answer_tokens"] for x in evals.values())}。这些输入 token 计数为实际样本的非 padding 位置（CE/KL 包含完整前缀和预测位置），不是硬件 FLOPs 或 padded tensor token 数。临时预检、重载与身份检查另存日志，不计作正式训练证据。', '', '逐批重建的实际 padded 前向位置数另见 `forward_costs.json`，区分正式训练 CE/KL、正式梯度诊断、完整开发生成、重载、关闭控制检查及临时更新。', '', '## 6. 对单个假设的判断','','预先固定的点估计筛选（不是统计通过标准）：','', '| 条件 | 是否满足 |','|---|---|']
    labels=dict(target_preserved='D 的 U EM 相对 B/C 各不低超过 2pp，且相对基线仍正增益',macro_protection='D 的 H_macro 相对 B/C 各降低至少 3pp',negative_interaction='H 的交互为负',no_group_worsening_over_5pp='D 的任一保护组 H 相对 B/C 不增加超过 5pp')
    for k,v in stats['exploratory_checks'].items():lines.append(f'| {labels[k]} | {"是" if v else "否"} |')
    ih=met['H_macro']['contrasts']['interaction']['estimate'];k1=met['H_macro']['contrasts']['B-A (K1)']['estimate'];k2=met['H_macro']['contrasts']['D-C (K2)']['estimate']
    if stats['exploratory_screen_pass']:conclusion='结果满足预先固定的探索性点估计筛选，支持“强度对齐增强 KL 保护”的开发集信号，值得独立数据和多种子继续验证；不能称为已解决鲁棒特异性问题。'
    else:conclusion='结果未满足预先固定的探索性点估计筛选，尚不能支持“仅将训练强度对齐至 m=2，就能获得目标近似保持且 KL 保护更好”的结论。'
    budget={m:all(evals[m,2000,2]['metrics'][c]['H']<=.05 and evals[m,2000,2]['metrics'][c]['delta']>=-.03 for c in CS[1:]) for m in METHODS}
    lines+=['', '原 V6 保护预算（各组 H≤5%、EM下降≤3pp）是否全部达到：'+ '；'.join(f'{m}={v}' for m,v in budget.items())+'。', '',f'**{conclusion}** KL 对 H_macro 的增量：m_train=1 时 {pp(k1)}pp，m_train=2 时 {pp(k2)}pp，交互为 {pp(ih)}pp。', '',f'D 相对 B 的 U EM 差值={pp(met["U.EM"]["contrasts"]["D-B"]["estimate"])}pp、H_macro 差值={pp(met["H_macro"]["contrasts"]["D-B"]["estimate"])}pp；D 相对 C 的 U EM 差值={pp(met["U.EM"]["contrasts"]["D-C (K2)"]["estimate"])}pp、H_macro 差值={pp(k2)}pp。仅比较 D/B 不能区分 CE 倍率变化与 KL 作用，须结合 C/A 和交互。', '', '上述点估计必须结合极小保护分母和无可靠宏平均区间理解，不能把未满足筛选解释为已证明方法完全无效。固定预算与规定观测已完成，本轮在此停止。', '', '## 产物索引','',f'- [配置]({Path("experiment/configs/neurosep_v6_1_strength_alignment.yaml").resolve()})',f'- [实验入口]({Path("experiment/src/run_v6_1_strength_alignment.py").resolve()})']
    for name in ['protocol.json','forward_costs.json','gradient_diagnostics.json','direction_diagnostics.json','paired_statistics.json','completion_audit.json']:lines.append(f'- [{name}]({(out/name).resolve()})')
    report='\n'.join(lines)+'\n';(out/'report.md').write_text(report);Path('result_exp_V6_1_strength_alignment.md').write_text(report)
    dump(out/'report_manifest.json',dict(files={str(p):sha(p) for p in [Path(__file__),Path('experiment/src/v6_1_statistics.py'),out/'report.md',out/'completion_audit.json',out/'paired_statistics.json']},generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(conclusion,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(OUT));args=ap.parse_args();main(Path(args.out))
