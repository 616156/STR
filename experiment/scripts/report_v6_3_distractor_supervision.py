"""V6.3 train-pool recovery diagnosis and dev observations; no model evaluation."""
import argparse,math,time
from pathlib import Path
import numpy as np
import torch
from experiment.src.v6_faithfulness_metrics import read,read_rows,dump,sha,harm_upper
from experiment.src.v6_faithfulness_model import tensor_sha
from experiment.src.run_v6_1_strength_alignment import equal,guard,OLD,CS
from experiment.src.run_v6_3_distractor_supervision import OUT,PREV,METHODS,metrics
from experiment.src.v6_3_statistics import statistics,decisions
from experiment.src.v6_3_weights import coefficient
STEPS=[0,500,1000,1500,2000]
NAMES={'S0':'Selective control','R':'Restore D repair','K':'Keep-only weight control'}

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
        expected_counts={c:dict(presented=sum(len(b[c]) for b in schedule),nonzero=sum(coefficient(m,c,btr[sid]['em'],cfg['schedule_weights'])>0 for b in schedule for sid in b[c]),coeff=sum(coefficient(m,c,btr[sid]['em'],cfg['schedule_weights']) for b in schedule for sid in b[c])) for c in CS}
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
            if m=='S0':assert equal(vec['P_actual'],vec['keep'])
            for c in ['N','O']:assert equal(vec[c+'_P_actual'],vec[c+'_keep'])
            if m=='R':
                for c in ['D1','D2']:assert equal(vec[c+'_P_actual'],vec[c+'_P_full'])
            if m in ['S0','K']:assert torch.count_nonzero(vec['D_repair_actual'])==0
            for prefix,groups in [('NO',['N','O']),('D',['D1','D2'])]:
                for key in ['keep','repair','K','keep_actual','repair_actual','P_actual']:assert torch.allclose(vec[prefix+'_'+key],sum(vec[c+'_'+key] for c in groups),rtol=1e-6,atol=1e-7)
            g['weighted_split_gradient_l2']=float((vec['P_actual']-vec['keep_actual']-vec['repair_actual']).norm())
            for key in vec:assert torch.allclose(tan[key],vec[key]-dd*torch.dot(dd,vec[key]),rtol=2e-5,atol=2e-7)
            error=float((vec['P_full']-vec['keep']-vec['repair']).norm());assert abs(error-g['full_vs_split_gradient_l2'])<1e-6
            gradient_errors.append(g['full_vs_split_gradient_relative']);grad.append(dict(step=s,**g))
        rr=read_rows(f/'train_step2000_m2.jsonl');assert [x['sample_id'] for x in rr]==[x['sample_id'] for x in trainbase]
        e=read(f/'train_evaluation.json');assert e['metrics']==metrics(trainbase,rr) and e['reload_matches']==24;reloads+=24;train_ev[m]=e
        for split in ['train','dev']:assert d['identity'][split]['matches']==24;identityn+=24
    assert all(x==schedules[0] for x in schedules) and schedules[0]==read(OLD/'runs/B5/42/schedule.json')
    assert all(pred[m,0]==pred['S0',0] for m in METHODS)
    assert len({d['ce_input_tokens'] for d in done.values()})==1 and len({d['kl_both_branches_input_tokens'] for d in done.values()})==1
    assert all(d['forward_costs']['formal_training/ce']==done['S0']['forward_costs']['formal_training/ce'] and d['forward_costs']['formal_training/kl_both_branches']==done['S0']['forward_costs']['formal_training/kl_both_branches'] for d in done.values())
    comparisons=[]
    def distance(a,b):
        a=a.double();b=b.double();return dict(cosine=float(torch.dot(a,b)/(a.norm()*b.norm())),l2=float((a-b).norm()))
    for s in STEPS:
        v=dict(step=s,vs_initial={m:distance(cp[m,s]['direction'],init) for m in METHODS},pairs={})
        for a,b in [('S0','R'),('K','R'),('S0','K')]:
            vv=distance(cp[a,s]['direction'],cp[b,s]['direction']);vv['output_changes']={}
            for c in CS+['all']:
                pairs=[(x,y) for x,y in zip(pred[a,s],pred[b,s]) if c=='all' or x['condition']==c]
                vv['output_changes'][c]=dict(n=len(pairs),normalized_changes=sum(x['normalized_answer']!=y['normalized_answer'] for x,y in pairs),token_changes=sum(x['generated_token_ids']!=y['generated_token_ids'] for x,y in pairs),correct_to_wrong=sum(x['em'] and not y['em'] for x,y in pairs),wrong_to_correct=sum(not x['em'] and y['em'] for x,y in pairs))
            v['pairs'][a+'/'+b]=vv
        comparisons.append(v)
    stats=statistics(base,{m:pred[m,2000] for m in METHODS});assert stats['metrics']['H_NO']['methods']['S0']['baseline_correct']==78
    dump(out/'paired_statistics.json',stats);dump(out/'gradient_diagnostics.json',dict(probe_manifest_sha256=sha(out/'probe_manifest.json'),counts=pc,records=grad));dump(out/'direction_diagnostics.json',comparisons)
    audit=dict(status='PASS',formal_updates=sum(d['formal_updates'] for d in done.values()),temporary_updates=read(out/'precheck/complete.json')['temporary_updates'],checkpoints=len(cp),dev_prediction_sets=len(pred),dev_predictions=sum(len(v) for v in pred.values()),train_prediction_sets=3,train_predictions=sum(len(read_rows(out/f'runs/{m}/42/train_step2000_m2.jsonl')) for m in METHODS),probe_records=len(grad),reload_matches=reloads,identity_matches=identityn,same_schedule=True,same_CE_forward_exposure=True,same_KL_forward_exposure=True,r_and_q_distinct_fields=True,R_K_D_cumulative_coefficient_match=True,R_not_K_per_step=True,common_initialized_step0_equal=True,model_frozen=True,diagnostics_preserve_state=True,weighted_gradient_and_metric_recomputation=True,max_probe_full_vs_split_gradient_relative=max(gradient_errors),S0_reproduction_exact=all(x['direction_exact'] and x['token_matches']==x['input_boundary_matches']==420 for x in repro),reproduction=repro,primary_train_D_counts_no_bootstrap=True,dev_H_NO_cluster_bootstrap=True,NO_independent_binomial_bound_used=False,no_test_or_general_evaluation=True)
    if not audit['S0_reproduction_exact']:audit['status']='PASS_WITH_REPRODUCTION_DEVIATION'
    assert (audit['formal_updates'],audit['temporary_updates'],audit['checkpoints'],audit['dev_prediction_sets'],audit['dev_predictions'],audit['train_predictions'])==(6000,6,15,15,6300,3204)
    dump(out/'completion_audit.json',audit)
    outcome=decisions({m:train_ev[m]['metrics'] for m in METHODS},{m:ev[m,2000]['metrics'] for m in METHODS});dump(out/'screening.json',outcome)
    costs={m:dict(physical_gpu=d['physical_gpu'],training_seconds=d['training_seconds'],process_seconds=d['elapsed_seconds'],peak_gpu_bytes=d['peak_gpu_bytes'],forward_costs=d['forward_costs'],exposures=d['coefficients']) for m,d in done.items()}
    costs['precheck']=read(out/'precheck/complete.json')['forward_costs'];costs['execution']=read(out/'execution.json');costs['definition']='Model-forward positions counted with a read-only pre-hook, including padding and finished rows still evaluated during generation; not FLOPs. Backward decomposition adds compute but no additional forward exposure.'
    dump(out/'forward_costs.json',costs)
    clipping={}
    for m in METHODS:
        hist=read(out/f'runs/{m}/42/history.json');norms=[h['gradient_norm'] for h in hist]
        assert all(h['clip_triggered']==(h['gradient_norm']>1) for h in hist)
        clipping[m]=dict(triggered=sum(h['clip_triggered'] for h in hist),fraction=float(np.mean([h['clip_triggered'] for h in hist])),median=float(np.median(norms)),p95=float(np.quantile(norms,.95)),maximum=max(norms),mean_update_l2=float(np.mean([h['update_norm'] for h in hist])))
    dump(out/'clipping.json',clipping)
    # Exact paired transitions on the fitted train pool: no bootstrap or significance claims.
    trainpred={m:read_rows(out/f'runs/{m}/42/train_step2000_m2.jsonl') for m in METHODS};baseidx={x['sample_id']:x for x in trainbase};transitions={}
    for ref,cur in [('S0','R'),('K','R'),('S0','K')]:
        transitions[cur+'-'+ref]={}
        for c in CS+['NO','D']:
            groups=['N','O'] if c=='NO' else ['D1','D2'] if c=='D' else [c]
            pairs=[(a,b) for a,b in zip(trainpred[ref],trainpred[cur]) if a['condition'] in groups];correct=[(a,b) for a,b in pairs if baseidx[a['sample_id']]['em']]
            transitions[cur+'-'+ref][c]=dict(n=len(pairs),baseline_correct=len(correct),baseline_correct_stratum=dict(both_kept=sum(a['em'] and b['em'] for a,b in correct),both_harmed=sum(not a['em'] and not b['em'] for a,b in correct),new_harms=sum(a['em'] and not b['em'] for a,b in correct),recovered=sum(not a['em'] and b['em'] for a,b in correct)),all_samples=dict(correct_to_wrong=sum(a['em'] and not b['em'] for a,b in pairs),wrong_to_correct=sum(not a['em'] and b['em'] for a,b in pairs),normalized_changes=sum(a['normalized_answer']!=b['normalized_answer'] for a,b in pairs)))
    dump(out/'train_paired_transitions.json',dict(train_bootstrap=False,comparisons=transitions))
    historical={}
    for m in ['F','W']:
        tf=PREV/f'runs/{m}/42/train_evaluation.json';df=PREV/f'runs/{m}/42/evaluation_step2000.json';historical[m]=dict(source='V6.2 historical only; excluded from new statistics and screening',train=read(tf)['metrics'],dev=read(df)['metrics'],files={str(tf):sha(tf),str(df):sha(df)})
    dump(out/'historical_reference.json',historical)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.dpi':150});figdir=out/'figures';figdir.mkdir(exist_ok=True);colors={'S0':'#0072B2','R':'#D55E00','K':'#009E73'}
    fig,axes=plt.subplots(1,3,figsize=(13,4));xx=np.arange(3)
    series=[[train_ev[m]['metrics']['H_D']['harms'] for m in METHODS],[100*ev[m,2000]['metrics']['U']['accuracy'] for m in METHODS],[ev[m,2000]['metrics']['H_NO']['harms'] for m in METHODS]]
    for ax,values,label in zip(axes,series,['Train D harms / 56 (fitted pool)','Dev U exact match (%)','Dev N/O harms / 78']):
        ax.bar(xx,values,color=[colors[m] for m in METHODS]);ax.set_xticks(xx,METHODS);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
        for x,y in zip(xx,values):ax.text(x,y,f'{y:g}',ha='center',va='bottom')
        ax.set_ylim(0,max(values)*1.15 if max(values)>0 else 1)
    fig.suptitle('V6.3 train-pool recovery diagnosis; fixed step2000 and m=2');fig.tight_layout();fig.savefig(figdir/'fixed_endpoints.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for m in METHODS:
        axes[0].plot(STEPS,[100*ev[m,s]['metrics']['U']['accuracy'] for s in STEPS],marker='o',label=m,color=colors[m]);axes[1].plot(STEPS,[100*ev[m,s]['metrics']['H_NO']['H'] for s in STEPS],marker='o',label=m,color=colors[m])
    for ax,label in zip(axes,['Dev U exact match (%)','Dev N/O harm (%)']):ax.set(xlabel='Optimizer step',ylabel=label);ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Dev trajectories are descriptive; no checkpoint selection');fig.tight_layout();fig.savefig(figdir/'dev_trajectories.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for m in METHODS:
        gs=[next(x for x in grad if x['method']==m and x['step']==s) for s in STEPS]
        for ax,key in zip(axes,['cos_Drepair_Dkeep_K','cos_Drepair_U','cos_Drepair_NOkeep_K']):ax.plot(STEPS,[g[key] for g in gs],marker='o',label=m,color=colors[m])
    for ax,label in zip(axes,['cos(D repair, D keep + D KL)','cos(D repair, U)','cos(D repair, N/O keep + N/O KL)']):ax.set(xlabel='Optimizer step',ylabel=label);ax.axhline(0,color='gray',linewidth=.7);ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Common unweighted tangent gradients; fixed train probe, m=2');fig.tight_layout();fig.savefig(figdir/'gradient_components.png');plt.close(fig)
    def pct(v):return '不可估计' if v is None else f'{100*v:.2f}%'
    def pp(v):return '不可估计' if v is None else f'{100*v:+.2f}'
    def ci(v):return '不可可靠估计' if v['ci95'] is None else '['+', '.join(f'{100*x:+.2f}' for x in v['ci95'])+']'
    def damage(v):return f'{v["harms"]}/{v["baseline_correct"]}'
    met=stats['metrics'];lines=['# V6.3 训练内干扰监督恢复诊断报告','',f'运行目录：`{out.resolve()}`。固定 seed42，S0/R/K 各 2,000 步，训练/评价/probe 倍率均为 2。主诊断是完整训练池 D1/D2 原正确题损害，同时检查开发 U/N/O/D；训练恢复不代表鲁棒泛化。','', '## 1. 固定终点：训练 D 与开发 U/N/O/D 并列','', '| 条件 | train D 合计 | train D1 | train D2 | dev U EM | dev U 增益 | dev N/O | dev N | dev O | dev D1 | dev D2 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        t=train_ev[m]['metrics'];d=ev[m,2000]['metrics'];lines.append(f'| {m} | {damage(t["H_D"])} ({pct(t["H_D"]["H"])}) | {damage(t["D1"])} | {damage(t["D2"])} | {pct(d["U"]["accuracy"])} | {pp(d["U"]["delta"])}pp | {damage(d["H_NO"])} | {damage(d["N"])} | {damage(d["O"])} | {damage(d["D1"])} | {damage(d["D2"])} |')
    lines+=['','所有损害均是“冻结基线原正确→当前错误”的计数。train D 分母 56、train N/O 分母 230；dev N/O 分母 78，dev D1/D2 分母 2/9。条件实例存在同题关联；train 是已参与拟合的固定池，不对它 bootstrap 后宣称确认性显著。','',f'![固定终点]({(figdir/"fixed_endpoints.png").resolve()})','', '| 条件 | train U EM | train U 增益 | train N/O | train N | train O |','|---|---:|---:|---:|---:|---:|']
    for m in METHODS:
        t=train_ev[m]['metrics'];lines.append(f'| {m} | {pct(t["U"]["accuracy"])} | {pp(t["U"]["delta"])}pp | {damage(t["H_NO"])} | {damage(t["N"])} | {damage(t["O"])} |')
    lines+=['','历史参照（来自 V6.2，并非本轮新增条件或种子，也未进入本轮统计/门槛）：','', '| 历史条件 | train D1 | train D2 | train D 合计 | dev U EM | dev N/O |','|---|---:|---:|---:|---:|---:|']
    for m,h in historical.items():
        t=h['train'];d=h['dev'];lines.append(f'| V6.2 {m} | {damage(t["D1"])} | {damage(t["D2"])} | {t["D1"]["harms"]+t["D2"]["harms"]}/56 | {pct(d["U"]["accuracy"])} | {damage(d["H_NO"])} |')
    lines+=['','## 2. R/S0、R/K 比较与配对转移','','| 比较 | train D 损害差 | train D1 差 | train D2 差 | train U 差(pp) | train N/O 损害差 | dev U 差(pp) | dev N/O 损害差 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for ref,cur in [('S0','R'),('K','R'),('S0','K')]:
        a=train_ev[ref]['metrics'];b=train_ev[cur]['metrics'];x=ev[ref,2000]['metrics'];y=ev[cur,2000]['metrics'];lines.append(f'| {cur}−{ref} | {b["H_D"]["harms"]-a["H_D"]["harms"]:+d} | {b["D1"]["harms"]-a["D1"]["harms"]:+d} | {b["D2"]["harms"]-a["D2"]["harms"]:+d} | {pp(b["U"]["accuracy"]-a["U"]["accuracy"])} | {b["H_NO"]["harms"]-a["H_NO"]["harms"]:+d} | {pp(y["U"]["accuracy"]-x["U"]["accuracy"])} | {y["H_NO"]["harms"]-x["H_NO"]["harms"]:+d} |')
    lines+=['','训练基线正确子集内的配对转移（“恢复”与“新增损害”均相对行中的前一方法）：','', '| 比较 | 组 | 原正确分母 | 两者保持 | 两者损害 | 恢复 | 新增损害 |','|---|---|---:|---:|---:|---:|---:|']
    for pair,groups in transitions.items():
        for c in ['D1','D2','D','NO']:
            x=groups[c];v=x['baseline_correct_stratum'];lines.append(f'| {pair} | {c} | {x["baseline_correct"]} | {v["both_kept"]} | {v["both_harmed"]} | {v["recovered"]} | {v["new_harms"]} |')
    lines+=['','dev 差值的双侧配对 95% 区间；以问题组同步重采样三条件 10,000 次，seed=20260913，单位 pp。','', '','|---|---|---:|---|---:|']
    for key in ['U.EM','H_NO']+[f'{c}.{k}' for c in CS[1:] for k in ['H','Repair']]:
        for name,v in met[key]['contrasts'].items():lines.append(f'| {key} | {name} | {pp(v["estimate"])} | {ci(v)} | {pct(v["undefined_fraction"])} |')
    lines+=['','没有将合并 N/O 的 78 个实例当独立二项样本计算精确界。遇到零分母时保留无定义重采样并标记对应区间，未删掉这些抽样再报告常规区间。所有 dev EM/F1/H/Repair/pure_F/异常/预算及差值均保存在 `paired_statistics.json`。','',f'![开发轨迹]({(figdir/"dev_trajectories.png").resolve()})','', '## 3. 全部 train/dev 条件行为','', '主评分保留原 V6 严格 EM、别名与归一化；pure_F 只比较规范化答案是否不同，双方同为空不额外计变化。H 与 Repair 的分母分别为基线正确数与错误数。推理统一开启方向，不将 r/q 用作推理门控。']
    for split,values in [('train',{m:train_ev[m]['metrics'] for m in METHODS}),('dev',{m:ev[m,2000]['metrics'] for m in METHODS})]:
        lines+=['',f'**{split}，step2000、m=2**','', '| 条件 | 类型 | n | EM | F1 | H（损害/原正确） | Repair（恢复/原错误） | pure_F | 异常 | 预算耗尽 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for m in METHODS:
            for c in CS:
                v=values[m][c];lines.append(f'| {m} | {c} | {v["n"]} | {pct(v["accuracy"])} | {pct(v["token_F1"])} | {pct(v["H"])} ({damage(v)}) | {pct(v["Repair"])} ({v["repairs"]}/{v["baseline_wrong"]}) | {pct(v["pure_F"])} | {pct(v["abnormal_rate"])} | {pct(v["budget_rate"])} |')
    lines+=['','## 4. 分开 D 与 N/O 的梯度证据','','共同 probe 为前 64 个训练问题组、倍率固定 2。所有 keep/repair 分量均含各保护组 1/4 权重及完整组分母；下表原始分量未乘策略系数，实际分量才使用 S0/R/K 权重。','', '| 条件 | U CE | NO keep | D keep | D repair | KL | 实际 NO keep | 实际 D keep | 实际 D repair |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        g=next(x for x in grad if x['method']==m and x['step']==2000);v=g['components'];vals=[g['L_U'],v['NO_keep'],v['D_keep'],v['D_repair'],g['KL'],v['NO_keep_actual'],v['D_keep_actual'],v['D_repair_actual']];lines.append('| '+m+' | '+' | '.join(f'{x:.6g}' for x in vals)+' |')
    lines+=['','| 条件 | cos(D repair,D keep+D KL) | cos(D repair,U) | cos(D repair,NO keep+NO KL) |','|---|---:|---:|---:|']
    for m in METHODS:
        g=next(x for x in grad if x['method']==m and x['step']==2000);lines.append('| '+m+' | '+' | '.join('不可估计' if g[k] is None else f'{g[k]:.6f}' for k in ['cos_Drepair_Dkeep_K','cos_Drepair_U','cos_Drepair_NOkeep_K'])+' |')
    lines+=['',f'![分组梯度]({(figdir/"gradient_components.png").resolve()})','', '| 条件 | 梯度分量 | 原始范数 | 切向范数 |','|---|---|---:|---:|']
    for m in METHODS:
        g=next(x for x in grad if x['method']==m and x['step']==2000)
        for key in ['U','NO_keep','NO_K','D_keep','D_repair','D_K','D_keep_actual','D_repair_actual','total_actual']+[c+'_'+k for c in ['D1','D2'] for k in ['keep','repair','K']]:lines.append(f'| {m} | {key} | {g["raw_norms"][key]:.6g} | {g["tangent_norms"][key]:.6g} |')
    lines+=['','以上 cos 全为切向夹角；零范数阈值 1e−10。局部一致或冲突只提供解释线索，不是 AdamW 与投影后更新的独立归因。BF16 分项反向导致的共同保护梯度相加相对误差最大为 '+f'{max(gradient_errors):.6g}，实际加权梯度拆分误差也已保存；没有据此改变 S0 正式反向顺序。','', '| step | S0/R cosine | S0/R L2 | K/R cosine | K/R L2 | S0/K cosine | S0/K L2 |','|---|---:|---:|---:|---:|---:|---:|']
    for d in comparisons:lines.append('| '+str(d['step'])+' | '+' | '.join(f'{d["pairs"][pair][key]:.8f}' for pair in ['S0/R','K/R','S0/K'] for key in ['cosine','l2'])+' |')
    lines+=['','## 5. 系数、裁剪、曝光与工程审计','', '| 类型 | 曝光槽位 | r=1 曝光 | S0 累计系数 | R 累计系数 | K 累计系数 |','|---|---:|---:|---:|---:|---:|']
    for c,v in p['schedule_coefficients'].items():lines.append(f'| {c} | {v["presented"]} | {v["r_exposures"]} | {v["coefficients"]["S0"]:.6f} | {v["coefficients"]["R"]:.6f} | {v["coefficients"]["K"]:.6f} |')
    lines+=['','K 的固定倒数权重为 D1='+f'{cfg["inverse_weights"]["D1"]:.9f}、D2={cfg["inverse_weights"]["D2"]:.9f}。R/K 只在完整 2,000 步的累计系数上匹配，不匹配 CE 值、梯度大小、方差、裁剪或 Adam 状态。正式 FP32 累计系数与理论值的误差核对阈值为 0.001。','', '| 前缀步数 | R D1 系数和 | K D1 系数和 | R D2 系数和 | K D2 系数和 |','|---|---:|---:|---:|---:|']
    for s in STEPS:
        values=[]
        for c in ['D1','D2']:
            for m in ['R','K']:
                h=read(out/f'runs/{m}/42/history.json')[:s];values.append(sum(x['terms'][c]['ce_coefficient_sum'] for x in h))
        lines.append('| '+str(s)+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    lines+=['','固定 probe 的实际系数和（相同清单，不强求 R/K 在此匹配）：','', '| 条件 | N | O | D1 | D2 |','|---|---:|---:|---:|---:|']
    for m in METHODS:
        g=next(x for x in grad if x['method']==m and x['step']==0);lines.append('| '+m+' | '+' | '.join(f'{g["parts"][c]["coefficient_sum"]:.6f}' for c in CS[1:])+' |')
    lines+=['','| 条件 | 裁剪次数/2000 | 裁剪比例 | 裁剪前范数中位数 | P95 | 最大值 | 平均方向更新 L2 |','|---|---:|---:|---:|---:|---:|---:|']
    for m,v in clipping.items():lines.append(f'| {m} | {v["triggered"]} | {pct(v["fraction"])} | {v["median"]:.5f} | {v["p95"]:.5f} | {v["maximum"]:.5f} | {v["mean_update_l2"]:.6f} |')
    lines+=['','| 条件 | 全部样本曝光 | 非零 CE 系数曝光 | CE 累计系数 | CE padded 前向位置 | KL 双分支 padded 前向位置 | 训练秒数 | 进程秒数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,d in done.items():
        v=d['coefficients'];co=d['forward_costs'];lines.append(f'| {m} | {sum(x["presented"] for x in v.values())} | {sum(x["nonzero_ce_coefficients"] for x in v.values())} | {sum(x["ce_coefficient_sum"] for x in v.values()):.6f} | {co["formal_training/ce"]["padded_positions"]} | {co["formal_training/kl_both_branches"]["padded_positions"]} | {d["training_seconds"]:.1f} | {d["elapsed_seconds"]:.1f} |')
    lines+=['',f'三组 CE/KL 正式前向曝光完全相同，零系数样本没有跳过、替换或补抽；r/q 分别保存。模型为冻结的 Gemma-2-2B-it（revision `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`），BF16/eager；仅训练 `model.layers[12]` 输出处 2,304 维 FP32 单位方向，beta={p["beta"]:.12f}。KL 参考分支始终 m=0，受控分支 m=2。', '',f'设备只使用 GPU6/7：S0/K 共享 GPU6，R 使用 GPU7。整轮墙钟 {costs["execution"]["wall_seconds"]:.1f} 秒（预检、训练与规定观测，不含报告排版）；进程时间不能相加当独占 GPU 时间。峰值显存：'+ '；'.join(f'{m}={done[m]["peak_gpu_bytes"]/2**30:.2f} GiB' for m in METHODS)+'。正式 CE/KL、probe、dev/train 生成、重载、关闭检查及预检前向开销在 `forward_costs.json` 中分开保存。', '',f'完成性审计：**{audit["status"]}**。正式更新 6,000 次、真实模型临时更新 6 次；15 个检查点、6,300 条 dev 与 3,204 条 train 正式生成、15 次正式 probe；{reloads} 条重载匹配、{identityn} 条关闭控制/无 hook/旧基线一致性匹配。底模前后指纹一致，诊断没有改变参数、优化器、现存梯度或 RNG。', '',f'S0 与 V6.2 S 的五个共同保存点方向、开发 token 与批次边界是否全部一致：**{audit["S0_reproduction_exact"]}**。所有生成指标已从保存的逐题文件重算。输入与代码哈希、实际曝光、系数和梯度向量均已核验。','', '## 6. 训练内恢复筛选、取舍与结论','', '以下是预先固定的探索性筛选，不是统计显著或鲁棒泛化通过标准。','', '| 相对 S0 的条件 | R | K |','|---|---|---|']
    labels=dict(train_D_recovery='train D 合计至少少损害 6 个，且 D1/D2 各至少少 2 个',train_U_NO_preserved='train U 不降超过 2pp，N/O 损害不多超过 2 个',dev_U_NO_preserved='dev U 不降超过 2pp且基线增益≥10pp；NO合计及单组容差各1个',dev_D_no_added_harms='dev D1/D2 单组损害均不增加')
    for key,label in labels.items():lines.append(f'| {label} | {"满足" if outcome["R_vs_S0"]["checks"][key] else "不满足"} | {"满足" if outcome["K_vs_S0"]["checks"][key] else "不满足"} |')
    lines+=['','R 相对 K 的增量标签还要求 R 先通过上述全部筛选：','', '| 增量条件 | 结果 |','|---|---|']
    ilabels=dict(train_D_at_least_two_fewer='R 的 train D 合计再少损害至少 2 个',train_each_D_not_worse='train D1/D2 各自不更差',train_U_preserved='train U 不比 K 低超过 2pp',dev_U_preserved='dev U 不比 K 低超过 2pp',dev_NO_preserved='dev NO 合计及单组损害不多于 K 超过 1 个')
    for key,label in ilabels.items():lines.append(f'| {label} | {"满足" if outcome["R_vs_K_incremental_checks"][key] else "不满足"} |')
    if outcome['R_incremental_signal']:verdict='R 达到全部训练内恢复筛选，并达到相对 K 的预设增量标签；支持错误干扰样本监督可能具有超出等累计正确样本增权的训练内作用。该标签不构成鲁棒泛化或因果机制的确认。'
    elif outcome['R_vs_S0']['passed'] and outcome['K_vs_S0']['passed']:verdict='R/K 均达到相对 S0 的恢复筛选，但 R 未达到相对 K 的增量标签；更支持增加干扰 CE 权重有作用，尚不能断言必须恢复错误干扰样本监督。'
    elif outcome['K_vs_S0']['passed'] and not outcome['R_vs_S0']['passed']:verdict='K 达到恢复筛选而 R 未达到；在本设置下，仅提高正确干扰样本权重更符合预设要求，“必须恢复错误 D 样本监督”的假设未获支持。'
    elif outcome['R_vs_S0']['passed']:verdict='R 达到相对 S0 的训练内恢复筛选，但未达到相对 K 的全部增量条件；支持恢复干扰监督的训练内行为信号，尚不能排除累计权重与优化轨迹差异的解释。'
    else:verdict='R/K 均未满足全部预设恢复筛选。应按表中的实际 D 恢复幅度及 U/N/O 取舍解释，不能将单项改善称为兼顾本轮目标。'
    lines+=['',f'**{verdict}**','']
    regressions=[]
    for m in ['R','K']:
        for c in ['D1','D2']:
            a=ev[m,2000]['metrics'][c];b=ev['S0',2000]['metrics'][c]
            if a['harms']>b['harms']:regressions.append(f'{m} 的 dev {c}：{damage(b)}→{damage(a)}')
    lines += [('优先限制：'+'；'.join(regressions)+'。训练 D 恢复不能抵消这些开发退化。') if regressions else 'dev D1/D2 没有比 S0 新增损害，只说明这批开发题未出现更多可见损害；D1 分母仅 2 且原先全损害，不能据此证明保持成功。']
    for m in ['R','K']:
        x=outcome[m+'_vs_S0'];lines+=['',f'{m}−S0：train D 损害 {x["train_D_harms_difference"]:+d} 个，train U {pp(x["train_U_difference"])}pp，train N/O 损害 {x["train_NO_harms_difference"]:+d} 个；dev U {pp(x["dev_U_difference"])}pp、dev N/O 损害 {x["dev_NO_harms_difference"]:+d} 个。']
    lines+=['','','', '三组固定预算与规定观测已完成，本轮在此停止。未追加 KL 权重、数据、难例、层/窗口、门控或第二种子实验。','', '## 产物索引','']
    for title,path in [('配置',Path('experiment/configs/neurosep_v6_3_distractor_supervision.yaml')),('执行入口',Path('experiment/src/run_v6_3_distractor_supervision.py'))]+[(name,out/name) for name in ['protocol.json','masks_weights.json','gradient_diagnostics.json','direction_diagnostics.json','paired_statistics.json','train_paired_transitions.json','screening.json','clipping.json','historical_reference.json','completion_audit.json','forward_costs.json']]:lines.append(f'- [{title}]({path.resolve()})')
    text='\n'.join(lines)+'\n';(out/'report.md').write_text(text);Path('result_exp_V6_3_distractor_supervision.md').write_text(text)
    dump(out/'report_manifest.json',dict(files={str(x):sha(x) for x in [Path(__file__),Path('experiment/src/v6_3_statistics.py'),out/'report.md',Path('result_exp_V6_3_distractor_supervision.md'),out/'completion_audit.json',out/'paired_statistics.json',out/'screening.json']},generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(verdict,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(OUT));a=ap.parse_args();main(Path(a.out))
