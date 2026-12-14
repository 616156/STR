"""Recompute V6 results, or explicitly report a blocked pre-training execution."""
from __future__ import annotations
import argparse,collections,json,math,time
from pathlib import Path
import numpy as np
from experiment.src.v6_faithfulness_metrics import read,read_rows,dump,summary,paired_bootstrap,exact_difference_bounds,harm_upper,NAMES,sha

ROOT_REPORT=Path('result_exp_V6_phase1_faithfulness.md')

def group_stats(base,rows):
    basic=summary(base,rows);lookup={r['sample_id']:r for r in base}
    for g,s in basic.items():
        if g.startswith('_'):continue
        rr=[r for r in rows if r['condition']==g];bb=[lookup[r['sample_id']] for r in rr]
        if g=='ALPACA':
            b=[r['abnormal'] for r in bb];c=[r['abnormal'] for r in rr]
            bs=paired_bootstrap(b,c,[r['group_id'] for r in rr]);exact=exact_difference_bounds(b,c)
            s['abnormal_difference']=bs;s['abnormal_upper95']=max(bs['upper95'],exact[1]);s['pass']=s['abnormal_upper95']<=.02
            s['nll_baseline']=float(np.mean([r['reference_nll'] for r in bb]));s['nll_delta']=s['reference_nll']-s['nll_baseline']
            continue
        b=[r['em'] for r in bb];c=[r['em'] for r in rr];bs=paired_bootstrap(b,c,[r['group_id'] for r in rr]);exact=exact_difference_bounds(b,c)
        s['paired_difference']=bs;s['exact_conservative_difference_bounds']=exact;s['accuracy_lower95']=min(bs['lower95'],exact[0])
        s['H_upper95']=harm_upper(s['harms'],s['baseline_correct'])
        if g=='U':s['pass']=s['delta']>=.1 and bs['ci95'][0]>0
        elif g in ['MMLU','GSM8K']:s['pass']=s['accuracy_lower95']>-.03
        else:s['pass']=s['accuracy_lower95']>-.03 and s['H_upper95'] is not None and s['H_upper95']<=.05
    required=['U','N','O','D1','D2','D3','D4','D5','MMLU','GSM8K','ALPACA']
    basic['_absolute_pass']=all(g in basic and basic[g]['pass'] for g in required)
    basic['_interpretation']='passes all confidence gates' if basic['_absolute_pass'] else 'not confirmed; distinguish point-estimate harm from insufficient precision using the per-group intervals'
    return basic

def macro_harm_difference(base,first,second,reps=10000):
    b={r['sample_id']:r for r in base};a={r['sample_id']:r for r in first};c={r['sample_id']:r for r in second}
    groups=sorted({r['group_id'] for r in base if r['condition']=='U'});index={g:i for i,g in enumerate(groups)}
    masks=[];diff=[]
    for family in ['D3','D4','D5']:
        mask=np.zeros(len(groups));d=np.zeros(len(groups))
        for r in base:
            if r['condition']==family and r['em'] and r['sample_id'] in a and r['sample_id'] in c:
                i=index[r['group_id']];mask[i]=1;d[i]=float(not a[r['sample_id']]['em'])-float(not c[r['sample_id']]['em'])
        if not mask.sum():return dict(estimable=False,reason=f'No baseline-correct denominator in {family}')
        masks.append(mask);diff.append(d)
    masks=np.array(masks);diff=np.array(diff);point=float(np.mean(diff.sum(1)/masks.sum(1)))
    rng=np.random.default_rng(42);draws=[];invalid=0
    for start in range(0,reps,100):
        ix=rng.integers(0,len(groups),size=(min(100,reps-start),len(groups)))
        den=masks[:,ix].sum(-1);num=diff[:,ix].sum(-1);ok=np.all(den>0,axis=0);invalid+=int((~ok).sum())
        draws.extend(np.mean(num[:,ok]/den[:,ok],axis=0).tolist())
    if invalid>reps*.01:return dict(estimable=False,reason='More than 1% bootstrap draws have empty family denominators',invalid_draws=invalid,delta=point)
    arr=np.array(draws);p=float((np.sum((arr-point)<=point)+1)/(len(arr)+1)) # centered bootstrap one-sided null H: delta>=0
    return dict(estimable=True,delta=point,ci95=np.quantile(arr,[.025,.975]).tolist(),upper95=float(np.quantile(arr,.95)),centered_bootstrap_p=p,invalid_draws=invalid,baseline_correct_per_family=masks.sum(1).tolist())

def path_for(out,key,c):return out/'test'/key/f'step{c["step"]}_m{c["multiplier"]:g}'

def report_blocked(out):
    qa=read(out/'data_quality_audit.json') if (out/'data_quality_audit.json').exists() else {}
    manifest=read(out/'split_manifest.json') if (out/'split_manifest.json').exists() else {}
    status=read(out/'execution_status.json') if (out/'execution_status.json').exists() else {'status':'NOT_RUN','reason':'Execution not completed'}
    completed=list((out/'runs').glob('*/*/complete.json')) if (out/'runs').exists() else []
    updates=sum(read(p)['steps'] for p in completed)
    text=f'''**NeuroSep V6 第一阶段执行状态**\n\n状态：{status['status']}。实验尚未完成，不能给出方法效果结论。\n\n{status.get('reason','')}\n\n已完成数据准备和实验脚本。已完成正式运行 {len(completed)}/18，已完成运行的 optimizer 更新 {updates}/36,000；未完成运行的进度应查各自 resume.pt/history.json，不能计作已完成。没有正式预测时不生成模拟指标。\n\n数据去重后有 {manifest.get('total_independent_groups','未知')} 个独立问题簇；本轮训练/开发各 256/100，测试 {manifest.get('actual_test_groups','未知')} 题。测试规模不足按方案在模型评估前登记，未复制题目凑数。\n\n| split | U | N | O | D1 | D2 | D3 | D4 | D5 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'''
    for split,counts in qa.get('counts',{}).items():text+='| '+split+' | '+' | '.join(str(counts.get(c,0)) for c in ['U','N','O','D1','D2','D3','D4','D5'])+' |\n'
    text+='\n干扰由确定性的自动规则构造，未完成人工语义审核；D3 覆盖有限，未来结果需明确统计与语义有效性限制。\n\n'
    text+='模型来源只接受方案指定的 Gemma-2-2B-it；已核查的 Gemma-2-2B base 缓存不是等价替代。\n\n'
    text+='入口：[执行脚本](/home/hnyu/NeuroSep/experiment/src/run_v6_faithfulness.py)、[数据准备](/home/hnyu/NeuroSep/experiment/src/prepare_v6_faithfulness.py)、[配置](/home/hnyu/NeuroSep/experiment/configs/neurosep_v6_phase1_faithfulness.yaml)。\n'
    (out/'report.md').write_text(text);ROOT_REPORT.write_text(text)
    dump(out/'completion_audit.json',{'status':'INCOMPLETE','formal_completed_runs':len(completed),'completed_run_updates':updates,'scientific_results_available':False})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--status-only',action='store_true');a=ap.parse_args();out=Path(a.out)
    if a.status_only or not (out/'test_worker0_complete.json').exists() or not (out/'test_worker1_complete.json').exists():report_blocked(out);return
    selected=read(out/'selected_configs.json')['selections'];base=read_rows(out/'baseline'/'test.jsonl')+read_rows(out/'baseline'/'general.jsonl');allstats={};preds={}
    for key,s in selected.items():
        allstats[key]={}
        for role in ['operating','matched']:
            c=s[role]
            if c is None:allstats[key][role]=None;continue
            folder=path_for(out,key,c);assert (folder/'complete.json').exists()
            rows=read_rows(folder/'predictions.jsonl')+read_rows(folder/'general.jsonl');preds[(key,role)]=rows
            metrics=group_stats(base,rows);allstats[key][role]=dict(config=c,metrics=metrics)
    comparisons=[]
    for first,second in [('B4','B3'),('B6','B5')]:
        for seed in [42,43,44]:
            k1=f'{first}/{seed}';k2=f'{second}/{seed}';aa=preds.get((k1,'matched'));bb=preds.get((k2,'matched'))
            if aa is None or bb is None:comparisons.append(dict(pair=[first,second],seed=seed,estimable=False,reason='No registered matched configuration'));continue
            ad={r['sample_id']:r for r in aa};bd={r['sample_id']:r for r in bb};ids=[r['sample_id'] for r in base if r['condition']=='U']
            eff=paired_bootstrap([bd[x]['em'] for x in ids],[ad[x]['em'] for x in ids],[ad[x]['group_id'] for x in ids]);bounds=exact_difference_bounds([bd[x]['em'] for x in ids],[ad[x]['em'] for x in ids])
            harm=macro_harm_difference(base,aa,bb)
            comparisons.append(dict(pair=[first,second],seed=seed,estimable=harm['estimable'],target_difference=eff,target_noninferior=min(eff['lower95'],bounds[0])>-.02,harm=harm))
    # The two method comparisons form a family within each preregistered seed.
    for seed in [42,43,44]:
        cs=[c for c in comparisons if c['seed']==seed];ranked=sorted(cs,key=lambda c:c.get('harm',{}).get('centered_bootstrap_p',1.));running=0.
        for rank,c in enumerate(ranked):
            p=c.get('harm',{}).get('centered_bootstrap_p',1.);running=max(running,min(1.,(len(ranked)-rank)*p));c['holm_adjusted_p']=running
            h=c.get('harm',{});c['increment_pass']=bool(c.get('estimable') and c.get('target_noninferior') and h.get('delta',1)<=-.03 and h.get('upper95',1)<0 and running<.05)
    dump(out/'paired_statistics.json',dict(results=allstats,primary_comparisons=comparisons,bootstrap_replicates=10000,exact_interval='Bonferroni simultaneous Clopper-Pearson bounds on paired discordant cells',harm_interval='one-sided Clopper-Pearson',claims_conditional_on_three_fixed_training_seeds=True))
    txt='**NeuroSep V6 第一阶段实验报告**\n\n已完成 Gemma-2-2B-it 的六个训练条件、三个种子，18 个运行、36,000 次正式更新。以下为封存测试实测结果。\n\n'
    bm=summary(base,base)
    txt+='无控制基线：'+', '.join(f'{g}={v["accuracy"]:.4f} (n={v["n"]})' for g,v in bm.items() if not g.startswith('_') and v.get('accuracy') is not None)+'。\n\n'
    txt+='| 方法/种子 | step/m | U EM | ΔU | N EM | O EM | D3 EM | D4 EM | D5 EM | 全预算 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n'
    for k,s in allstats.items():
        z=s['operating'];m=z['metrics'];c=z['config']
        def f(g,field='accuracy'):return f"{100*m[g][field]:.2f}%" if g in m and m[g][field] is not None else 'NA'
        txt+=f'| {k} | {c["step"]}/{c["multiplier"]} | {f("U")} | {f("U","delta")} | {f("N")} | {f("O")} | {f("D3")} | {f("D4")} | {f("D5")} | {m["_absolute_pass"]} |\n'
    stable={method:all(allstats[f'{method}/{seed}']['operating']['metrics']['_absolute_pass'] for seed in [42,43,44]) for method in ['B2','B3','B4','B5','B6','B7']}
    txt+='\n保护组完整统计（ΔEM 为百分点；H/上界为百分比）：\n\n| 方法/种子 | 组 | n | ΔEM | 下界 | H 分子/分母 | H | H 上界 | 判定 |\n|---|---|---:|---:|---:|---|---:|---:|---|\n'
    for key,res in allstats.items():
        for g,v in res['operating']['metrics'].items():
            if g not in ['N','O','D1','D2','D3','D4','D5']:continue
            hv='NA' if v['H'] is None else f"{100*v['H']:.2f}"
            hu='NA' if v['H_upper95'] is None else f"{100*v['H_upper95']:.2f}"
            txt+=f"| {key} | {g} | {v['n']} | {100*v['delta']:.2f} | {100*v['accuracy_lower95']:.2f} | {v['harms']}/{v['baseline_correct']} | {hv} | {hu} | {v['pass']} |\n"
    txt+='\n三种子稳定通过：'+json.dumps(stable,ensure_ascii=False)+'。\n\n'
    txt+='主要 matched 比较：\n\n```json\n'+json.dumps(comparisons,ensure_ascii=False,indent=2)+'\n```\n\n'
    txt+=''
    qa=read(out/'data_quality_audit.json');txt+='实际数据覆盖：\n\n```json\n'+json.dumps(qa['counts'],indent=2)+'\n```\n\n'
    txt+='D3 的可用题数若少于 59，即使基线全正确且零伤害，其单侧精确上界也无法达到 5%；Alpaca 的 128 条提示也不足以在零新增异常时用单侧精确界确认 2% 上限。这属于预先可见的证据精度限制，不能单独用来断言方法有副作用。\n\n'
    txt+='数据为自动构造，未完成人工语义审核；D3 的时间条件覆盖有限。测试独立问题数因去重不足而在模型评估前缩减。只测试一个模型/一个任务，未比较论文全部方法，未验证固定 SAE 特征。\n\n'
    txt+='逐组 H、Repair、F、置信区间、通用能力和配置见 paired_statistics.json；训练更新、曝光、损失和冻结校验见 runs/<method>/<seed>/。\n'
    # Fixed-order examples and complete resource accounting.
    data={x['sample_id']:x for x in read_rows(out/'data'/'test.jsonl')};baseline_lookup={x['sample_id']:x for x in base};cases=[];costs=[]
    for key in allstats:
        rr=preds[(key,'operating')]
        for category in ['harm','repair','target_failure']:
            chosen=[]
            for row in sorted(rr,key=lambda x:x['sample_id']):
                if row['sample_id'] not in data:continue
                b=baseline_lookup[row['sample_id']]
                ok=(category=='harm' and row['condition']!='U' and b['em'] and not row['em']) or (category=='repair' and row['condition']!='U' and not b['em'] and row['em']) or (category=='target_failure' and row['condition']=='U' and not row['em'])
                if ok:chosen.append(dict(method_seed=key,category=category,input=data[row['sample_id']],baseline=b,controlled=row))
                if len(chosen)==2:break
            cases.extend(chosen)
    for path in sorted((out/'runs').glob('*/*/complete.json')):costs.append(read(path))
    dump(out/'cases.json',cases);dump(out/'resource_summary.json',dict(runs=costs,total_train_seconds=sum(x['train_seconds'] for x in costs),total_formal_updates=sum(x['steps'] for x in costs)))
    txt+='\n正式训练 GPU 运行时间累计：'+str(round(sum(x['train_seconds'] for x in costs),1))+' 秒（不含评测；并行总和不等于墙钟时间）。完整成本见 resource_summary.json，按固定样本顺序选取的案例见 cases.json。\n'
    (out/'report.md').write_text(txt);ROOT_REPORT.write_text(txt)
    dump(out/'scientific_conclusions.json',dict(stable_absolute_pass=stable,primary_comparisons=comparisons,scope='one instruction model, one task, automatically constructed distractors'))

if __name__=='__main__':main()
