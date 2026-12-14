"""V6.4 train-pool recovery diagnosis and dev observations; no model evaluation."""
import argparse,math,time
from pathlib import Path
import numpy as np
import torch
from experiment.src.v6_faithfulness_metrics import read,read_rows,dump,sha,harm_upper
from experiment.src.v6_faithfulness_model import tensor_sha
from experiment.src.run_v6_1_strength_alignment import equal,guard,OLD,CS
from experiment.src.run_v6_4_partial_distractor_repair import OUT,PREV,METHODS,ENDPOINTS,metrics
from experiment.src.v6_4_statistics import statistics,decisions
from experiment.src.v6_4_weights import coefficient,ETAS
STEPS=[0,500,1000,1500,2000]
PAIRS=[('E0','E05'),('E1','E05'),('E0','E025'),('E1','E025')]
ALL_PAIRS=[(a,b) for i,a in enumerate(METHODS) for b in METHODS[i+1:]]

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
            if m=='E0':assert equal(vec['P_actual'],vec['keep'])
            for c in ['N','O']:assert equal(vec[c+'_P_actual'],vec[c+'_keep'])
            if m=='E1':
                for c in ['D1','D2']:assert equal(vec[c+'_P_actual'],vec[c+'_P_full'])
            if m=='E0':assert torch.count_nonzero(vec['D_repair_actual'])==0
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
    assert all(pred[m,0]==pred['E0',0] for m in METHODS)
    assert len({d['ce_input_tokens'] for d in done.values()})==1 and len({d['kl_both_branches_input_tokens'] for d in done.values()})==1
    assert all(d['forward_costs']['formal_training/ce']==done['E0']['forward_costs']['formal_training/ce'] and d['forward_costs']['formal_training/kl_both_branches']==done['E0']['forward_costs']['formal_training/kl_both_branches'] for d in done.values())
    comparisons=[]
    def distance(a,b):
        a=a.double();b=b.double();return dict(cosine=float(torch.dot(a,b)/(a.norm()*b.norm())),l2=float((a-b).norm()))
    for s in STEPS:
        v=dict(step=s,vs_initial={m:distance(cp[m,s]['direction'],init) for m in METHODS},pairs={})
        for a,b in ALL_PAIRS:
            vv=distance(cp[a,s]['direction'],cp[b,s]['direction']);vv['output_changes']={}
            for c in CS+['all']:
                pairs=[(x,y) for x,y in zip(pred[a,s],pred[b,s]) if c=='all' or x['condition']==c]
                vv['output_changes'][c]=dict(n=len(pairs),normalized_changes=sum(x['normalized_answer']!=y['normalized_answer'] for x,y in pairs),token_changes=sum(x['generated_token_ids']!=y['generated_token_ids'] for x,y in pairs),correct_to_wrong=sum(x['em'] and not y['em'] for x,y in pairs),wrong_to_correct=sum(not x['em'] and y['em'] for x,y in pairs))
            v['pairs'][a+'/'+b]=vv
        comparisons.append(v)
    stats=statistics(base,{m:pred[m,2000] for m in METHODS});assert stats['metrics']['H_NO']['methods']['E0']['baseline_correct']==78
    dump(out/'paired_statistics.json',stats);dump(out/'gradient_diagnostics.json',dict(probe_manifest_sha256=sha(out/'probe_manifest.json'),counts=pc,records=grad));dump(out/'direction_diagnostics.json',comparisons)
    audit=dict(status='PASS',formal_updates=sum(d['formal_updates'] for d in done.values()),temporary_updates=read(out/'precheck/complete.json')['temporary_updates'],checkpoints=len(cp),dev_prediction_sets=len(pred),dev_predictions=sum(len(v) for v in pred.values()),train_prediction_sets=4,train_predictions=sum(len(read_rows(out/f'runs/{m}/42/train_step2000_m2.jsonl')) for m in METHODS),probe_records=len(grad),reload_matches=reloads,identity_matches=identityn,same_schedule=True,same_CE_forward_exposure=True,same_KL_forward_exposure=True,r_and_q_distinct_fields=True,fixed_eta_coefficients_verified=True,common_initialized_step0_equal=True,model_frozen=True,diagnostics_preserve_state=True,weighted_gradient_and_metric_recomputation=True,max_probe_full_vs_split_gradient_relative=max(gradient_errors),endpoints_reproduction_exact=all(x['direction_exact'] and x['token_matches']==x['input_boundary_matches']==420 for x in repro),reproduction=repro,primary_train_D_counts_no_bootstrap=True,dev_H_NO_cluster_bootstrap=True,NO_independent_binomial_bound_used=False,no_test_or_general_evaluation=True)
    if not audit['endpoints_reproduction_exact']:audit['status']='PASS_WITH_REPRODUCTION_DEVIATION'
    assert (audit['formal_updates'],audit['temporary_updates'],audit['checkpoints'],audit['dev_prediction_sets'],audit['dev_predictions'],audit['train_predictions'])==(8000,8,20,20,8400,4272)
    audit['endpoint_histories']={m:read(out/f'runs/{m}/42/endpoint_history_reproduction.json') for m in ENDPOINTS}
    audit['endpoints_reproduction_exact']=audit['endpoints_reproduction_exact'] and len(repro)==10 and all(x['exact'] and x['steps']==2000 for x in audit['endpoint_histories'].values())
    if not audit['endpoints_reproduction_exact']:audit['status']='PASS_WITH_REPRODUCTION_DEVIATION'
    dump(out/'completion_audit.json',audit)
    outcome=decisions({m:train_ev[m]['metrics'] for m in METHODS},{m:ev[m,2000]['metrics'] for m in METHODS});dump(out/'candidate.json',outcome)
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
    for ref,cur in PAIRS:
        transitions[cur+'-'+ref]={}
        for c in CS+['NO','D']:
            groups=['N','O'] if c=='NO' else ['D1','D2'] if c=='D' else [c]
            pairs=[(a,b) for a,b in zip(trainpred[ref],trainpred[cur]) if a['condition'] in groups];correct=[(a,b) for a,b in pairs if baseidx[a['sample_id']]['em']]
            transitions[cur+'-'+ref][c]=dict(n=len(pairs),baseline_correct=len(correct),baseline_correct_stratum=dict(both_kept=sum(a['em'] and b['em'] for a,b in correct),both_harmed=sum(not a['em'] and not b['em'] for a,b in correct),new_harms=sum(a['em'] and not b['em'] for a,b in correct),recovered=sum(not a['em'] and b['em'] for a,b in correct)),all_samples=dict(correct_to_wrong=sum(a['em'] and not b['em'] for a,b in pairs),wrong_to_correct=sum(not a['em'] and b['em'] for a,b in pairs),normalized_changes=sum(a['normalized_answer']!=b['normalized_answer'] for a,b in pairs)))
    dump(out/'train_paired_transitions.json',dict(train_bootstrap=False,comparisons=transitions))
    # Paired transitions also on dev, retaining original baseline strata.
    devtrans={}
    for ref,cur in PAIRS:
        devtrans[cur+'-'+ref]={}
        lookup={x['sample_id']:x for x in base}
        for c in CS+['NO','D']:
            groups=['N','O'] if c=='NO' else ['D1','D2'] if c=='D' else [c]
            pairs=[(a,b) for a,b in zip(pred[ref,2000],pred[cur,2000]) if a['condition'] in groups]
            correct=[(a,b) for a,b in pairs if lookup[a['sample_id']]['em']]
            devtrans[cur+'-'+ref][c]=dict(n=len(pairs),baseline_correct=len(correct),baseline_correct_stratum=dict(both_kept=sum(a['em'] and b['em'] for a,b in correct),both_harmed=sum(not a['em'] and not b['em'] for a,b in correct),new_harms=sum(a['em'] and not b['em'] for a,b in correct),recovered=sum(not a['em'] and b['em'] for a,b in correct)))
    dump(out/'dev_paired_transitions.json',dict(comparisons=devtrans))
    historical={}
    tf=PREV/'runs/K/42/train_evaluation.json';df=PREV/'runs/K/42/evaluation_step2000.json'
    historical['K']=dict(source='V6.3 historical only; excluded from new statistics and screening',train=read(tf)['metrics'],dev=read(df)['metrics'],files={str(tf):sha(tf),str(df):sha(df)})
    dump(out/'historical_reference.json',historical)
    make_report(out,p,done,ev,train_ev,grad,comparisons,stats,outcome,costs,clipping,transitions,devtrans,historical,audit)


def make_report(out,p,done,ev,train_ev,grad,comparisons,stats,outcome,costs,clipping,transitions,devtrans,historical,audit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.dpi':150})
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    colors=dict(zip(METHODS,['#0072B2','#009E73','#CC79A7','#D55E00']))
    tm={m:train_ev[m]['metrics'] for m in METHODS};dm={m:ev[m,2000]['metrics'] for m in METHODS}
    fig,axes=plt.subplots(2,3,figsize=(13,8));xx=[ETAS[m] for m in METHODS]
    series=[([tm[m]['H_D']['harms'] for m in METHODS],'Train D harms / 56'),([100*tm[m]['U']['accuracy'] for m in METHODS],'Train U EM (%)'),([tm[m]['H_NO']['harms'] for m in METHODS],'Train N/O harms / 230'),([dm[m]['H_D']['harms'] for m in METHODS],'Dev D harms / 11 (small denominator)'),([100*dm[m]['U']['accuracy'] for m in METHODS],'Dev U EM (%)'),([dm[m]['H_NO']['harms'] for m in METHODS],'Dev N/O harms / 78')]
    for ax,(values,label) in zip(axes.flat,series):
        ax.scatter(xx,values,c=[colors[m] for m in METHODS],s=60)
        for x,y,m in zip(xx,values,METHODS):ax.annotate(f'{m}: {y:g}',(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
        ax.set(xlabel='Training D repair weight (eta)',ylabel=label,xticks=xx);ax.margins(x=.2,y=.3);ax.grid(alpha=.2)
    # Historical K is a reference level, not an eta point or paired arm.
    h=historical['K']
    for ax,value in [(axes[0,0],h['train']['H_D']['harms']),(axes[1,1],100*h['dev']['U']['accuracy']),(axes[1,2],h['dev']['H_NO']['harms'])]:
        ax.axhline(value,color='gray',ls=':',label='Historical V6.3 K');ax.legend(fontsize=8)
    fig.suptitle('V6.4 fixed step2000, m=2; only four measured eta values, no interpolation');fig.tight_layout();fig.savefig(figdir/'eta_behavior.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for m in METHODS:
        hist=read(out/f'runs/{m}/42/history.json')
        axes[0].plot([x['step'] for x in hist],[x['loss'] for x in hist],label=m,alpha=.55,color=colors[m])
        axes[1].plot(STEPS,[100*ev[m,s]['metrics']['U']['accuracy'] for s in STEPS],marker='o',label=m,color=colors[m])
        axes[2].plot(STEPS,[ev[m,s]['metrics']['H_NO']['harms'] for s in STEPS],marker='o',label=m,color=colors[m])
    for ax,label in zip(axes,['Actual training loss (weights differ)','Dev U EM (%)','Dev N/O harms / 78']):ax.set(xlabel='Optimizer step',ylabel=label);ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Trajectories are descriptive; no checkpoint selection');fig.tight_layout();fig.savefig(figdir/'trajectories.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for m in METHODS:
        gs=[next(g for g in grad if g['method']==m and g['step']==s) for s in STEPS]
        for ax,key in zip(axes,['cos_Drepair_Dkeep_K','cos_Drepair_U','cos_Drepair_NOkeep_K']):ax.plot(STEPS,[g[key] for g in gs],marker='o',label=m,color=colors[m])
    for ax,label in zip(axes,['cos(D repair, D keep + D KL)','cos(D repair, U)','cos(D repair, N/O keep + N/O KL)']):ax.set(xlabel='Optimizer step',ylabel=label);ax.axhline(0,color='gray',lw=.7);ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Common unweighted tangent gradients; fixed probe, m=2');fig.tight_layout();fig.savefig(figdir/'gradient_components.png');plt.close(fig)
    def pct(v):return '不可估计' if v is None else f'{100*v:.2f}%'
    def pp(v):return '不可估计' if v is None else f'{100*v:+.2f}'
    def damage(v):return f'{v["harms"]}/{v["baseline_correct"]}'
    def ci(v):return '不可可靠估计' if v['ci95'] is None else '['+', '.join(f'{100*x:+.2f}' for x in v['ci95'])+']'
    lines=['# V6.4 部分恢复干扰纠错监督实验报告','',f'运行目录：`{out.resolve()}`。E0/E025/E05/E1 分别使用训练纠错权重 eta=0/0.25/0.5/1，seed42，各 2,000 步。共同固定终点为 step2000、干预倍率 m=2。唯一改变的是 D1/D2 基线原错误题的正确答案 CE 系数。U 为目标上下文忠实性条件，N/O 为常规保护，D1/D2 为干扰条件。','', '## 1. 四条件固定终点全表','', '| 条件 | eta | train D | train D1 | train D2 | train U EM | train U 增益 | train NO | train N | train O |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        t=tm[m];lines.append(f'| {m} | {ETAS[m]} | {damage(t["H_D"])} | {damage(t["D1"])} | {damage(t["D2"])} | {pct(t["U"]["accuracy"])} | {pp(t["U"]["delta"])}pp | {damage(t["H_NO"])} | {damage(t["N"])} | {damage(t["O"])} |')
    lines+=['','| 条件 | dev U EM | dev U 增益 | dev NO | dev N | dev O | dev D1 | dev D2 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        d=dm[m];lines.append(f'| {m} | {pct(d["U"]["accuracy"])} | {pp(d["U"]["delta"])}pp | {damage(d["H_NO"])} | {damage(d["N"])} | {damage(d["O"])} | {damage(d["D1"])} | {damage(d["D2"])} |')
    lines+=['','损害是“冻结无控制基线原正确→当前错误”。train D 分母 56、train NO 分母 230；dev NO 分母 78、dev D1/D2 分母 2/9。训练池已参与拟合，不作为独立泛化证据。', '', '## 2. 预定主要与辅助比较','', '主要比较为 E05−E0、E05−E1；E025 的两个比较始终是预定辅助分析。所有差值均为减号前条件减去减号后参照，损害差为负表示改善。','', '| 类别 | 比较 | train D 差 | D1 差 | D2 差 | train U 差(pp) | train NO 差 | dev U 差(pp) | dev NO 差 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for ref,cur in PAIRS:
        a,b,x,y=tm[ref],tm[cur],dm[ref],dm[cur]
        lines.append(f'| {"主要" if cur=="E05" else "辅助"} | {cur}−{ref} | {b["H_D"]["harms"]-a["H_D"]["harms"]:+d} | {b["D1"]["harms"]-a["D1"]["harms"]:+d} | {b["D2"]["harms"]-a["D2"]["harms"]:+d} | {pp(b["U"]["accuracy"]-a["U"]["accuracy"])} | {b["H_NO"]["harms"]-a["H_NO"]["harms"]:+d} | {pp(y["U"]["accuracy"]-x["U"]["accuracy"])} | {y["H_NO"]["harms"]-x["H_NO"]["harms"]:+d} |')
    lines+=['','dev 同一批 100 个问题组对四条件同步重采样 10,000 次，seed20260913。双侧 95% 区间单位为百分点；未校正历次开发集复用和候选选择，不含种子不确定性。','', '','|---|---|---:|---|---:|']
    for key in ['U.EM','H_NO']+[f'{c}.{k}' for c in CS[1:] for k in ['H','Repair']]:
        for name,v in stats['metrics'][key]['contrasts'].items():lines.append(f'| {key} | {name} | {pp(v["estimate"])} | {ci(v)} | {pct(v["undefined_fraction"])} |')
    lines+=['','N/O 同题实例保留聚类，未作为 78 个独立二项试验。无定义抽样不删除，存在零分母时对应区间标记不可可靠估计。全部 dev 指标和差值见 paired_statistics.json；train 不做 bootstrap 显著性检验。','', '## 3. 联合筛选与唯一候选','', '| 相对本轮 E0 的固定规则 | E025 | E05 |','|---|---|---|']
    labels=dict(train_D_recovery='train D 至少少损害 6 个，D1/D2 各至少少 2 个',train_U_NO_preserved='train U 不低超过 2pp，NO 损害不增加超过 2 个',dev_U_NO_preserved='dev U 不低超过 2pp且基线增益≥10pp；NO合计及N/O各自损害不增加超过1个',dev_D_no_added_harms='dev D1/D2 各自损害不增加')
    for k,label in labels.items():lines.append('| '+label+' | '+' | '.join('通过' if outcome['screens'][m]['checks'][k] else '未通过' for m in ['E025','E05'])+' |')
    selected=outcome['candidate']
    verdict=f'唯一后续候选为 **{selected}（eta={outcome["d_repair_weight"]}）**。当前设置下发现通过探索性联合筛选的开发候选，尚需独立验证。' if selected else '唯一后续候选为 **null**。两个中间权重均未通过全部预设筛选，本次固定网格未找到兼顾训练干扰保持与 U/N/O 容差的配置。'
    lines+=['',verdict,'','候选只允许 E025/E05；若都通过选较小 eta，若均失败则 null。E05 的主要分析身份不因 E025 表现改变。参与候选选择的训练/开发成绩不属于未经选择的独立验证成绩。']
    for m in ['E025','E05']:
        x=outcome['screens'][m];ref=tm['E1'];dr=dm['E1']
        lines+=['',f'{m} 对 E0：train D 损害 {x["train_D_harms_difference"]:+d} 个，train U {pp(x["train_U_difference"])}pp，train NO 损害 {x["train_NO_harms_difference"]:+d} 个；dev U {pp(x["dev_U_difference"])}pp、dev NO 损害 {x["dev_NO_harms_difference"]:+d} 个。对 E1：train D 多损害 {tm[m]["H_D"]["harms"]-ref["H_D"]["harms"]:+d} 个，train U {pp(tm[m]["U"]["accuracy"]-ref["U"]["accuracy"])}pp；dev U {pp(dm[m]["U"]["accuracy"]-dr["U"]["accuracy"])}pp、dev NO 损害 {dm[m]["H_NO"]["harms"]-dr["H_NO"]["harms"]:+d} 个。']
    lines+=['','## 4. 权重曲线、训练轨迹与完整行为','',f'![权重—行为]({(figdir/"eta_behavior.png").resolve()})','', '图中只有四个真实训练权重点，不对离散输出进行插值。灰线 K 是 V6.3 历史参照，不是第五个 eta，不参与本轮统计和筛选。', '',f'![训练与开发轨迹]({(figdir/"trajectories.png").resolve()})','', '各点统一取 step2000，不挑选中间最优 step。实际训练损失因权重不同不能直接当行为优劣。主评分保留原 V6 严格 EM、别名及归一化，pure_F 仅比较规范化答案。推理统一开启控制，不按类型、答案或 r/q 门控。']
    for split,values in [('train',tm),('dev',dm)]:
        lines+=['',f'**{split}，step2000、m=2**','', '| 条件 | 类型 | n | EM | F1 | H（损害/原正确） | Repair（修复/原错误） | pure_F | 异常 | 预算耗尽 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for m in METHODS:
            for c in CS:
                v=values[m][c];lines.append(f'| {m} | {c} | {v["n"]} | {pct(v["accuracy"])} | {pct(v["token_F1"])} | {pct(v["H"])} ({damage(v)}) | {pct(v["Repair"])} ({v["repairs"]}/{v["baseline_wrong"]}) | {pct(v["pure_F"])} | {pct(v["abnormal_rate"])} | {pct(v["budget_rate"])} |')
    lines+=['','**训练与开发基线原正确子集的配对转移**。恢复/新增损害相对减号后的参照方法。','', '| 集合 | 比较 | 类型 | 原正确分母 | 双方保持 | 双方损害 | 恢复 | 新增损害 |','|---|---|---|---:|---:|---:|---:|---:|']
    for split,trans in [('train',transitions),('dev',devtrans)]:
        for pair,groups in trans.items():
            for c in CS+['NO','D']:
                x=groups[c];v=x['baseline_correct_stratum'];lines.append(f'| {split} | {pair} | {c} | {x["baseline_correct"]} | {v["both_kept"]} | {v["both_harmed"]} | {v["recovered"]} | {v["new_harms"]} |')
    lines+=['','## 5. 分项梯度与优化诊断','', '固定前64个训练问题组，m=2。共同未加权 keep/repair 使用完整组分母和1/4宏平均；实际 D repair 才乘 eta。下表均为最终 probe。','', '| 条件 | U CE | NO keep | D keep | 原始 D repair | KL | 实际 D repair |','|---|---:|---:|---:|---:|---:|---:|']
    final={m:next(g for g in grad if g['method']==m and g['step']==2000) for m in METHODS}
    for m,g in final.items():
        v=g['components'];values=[g['L_U'],v['NO_keep'],v['D_keep'],v['D_repair'],g['KL'],v['D_repair_actual']];lines.append('| '+m+' | '+' | '.join(f'{x:.6g}' for x in values)+' |')
    lines+=['','| 条件 | cos(Drepair,U) | cos(Drepair,Dkeep+DKL) | cos(Drepair,NOkeep+NOKL) | 加权Drepair/U切向范数比 | 加权Drepair/(keep+KL)切向范数比 |','|---|---:|---:|---:|---:|---:|']
    for m,g in final.items():lines.append('| '+m+' | '+' | '.join('不可估计' if g[k] is None else f'{g[k]:.6g}' for k in ['cos_Drepair_U','cos_Drepair_Dkeep_K','cos_Drepair_NOkeep_K','weighted_Drepair_vs_U','weighted_Drepair_vs_keep_K'])+' |')
    lines+=['',f'![分项梯度轨迹]({(figdir/"gradient_components.png").resolve()})','', '| 条件 | 分量 | 原始范数 | 切向范数 |','|---|---|---:|---:|']
    for m,g in final.items():
        for key in ['U','NO_keep','NO_K','D_keep','D_repair','D_K','K','D_repair_actual','total_actual']:lines.append(f'| {m} | {key} | {g["raw_norms"][key]:.6g} | {g["tangent_norms"][key]:.6g} |')
    lines+=['','零范数阈值1e−10。梯度夹角仅是局部线索，不能独立归因 AdamW、裁剪与单位球投影后的实际更新。加权 loss 降低不等于原始 D repair loss 改善；eta 减半不等于实际更新贡献减半。','', '| 条件 | 裁剪次数/2000 | 裁剪比例 | 裁剪前范数中位数 | P95 | 最大值 | 平均方向更新L2 |','|---|---:|---:|---:|---:|---:|---:|']
    for m,v in clipping.items():lines.append(f'| {m} | {v["triggered"]} | {pct(v["fraction"])} | {v["median"]:.5f} | {v["p95"]:.5f} | {v["maximum"]:.5f} | {v["mean_update_l2"]:.6f} |')
    lines+=['','| step | 方向对 | cosine | L2 |','|---|---|---:|---:|']
    for d in comparisons:
        for pair,v in d['pairs'].items():lines.append(f'| {d["step"]} | {pair} | {v["cosine"]:.8f} | {v["l2"]:.8f} |')
    lines+=['','## 6. 协议、系数、复现与计算成本','',f'底模 Gemma-2-2B-it revision `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`，BF16/eager，完全冻结；只训练 model.layers[12] 输出处 2,304维 FP32单位方向，beta={p["beta"]:.12f}。四组从同一原始DiffMean初始化及新优化器开始。AdamW与学习率日程、裁剪和投影完全沿用。','', 'N/O CE系数为r；D CE系数为r+eta(1-r)，U全量。r为冻结基线严格正确，q=r且正常终止，独立保存。KL仅q=1，完整组分母、全词表FP32、原回答前缀及实际终止token；参考m=0、受控m=2、lambda_kl=1。每步4U+1N+1O+1D1+1D2，microbatch4；零CE系数样本也前向。生成greedy、batch8、left padding、64新token及EOS/回合终止规则，输入顺序与逐条件批次边界保持不变。','', '| 类型 | 曝光 | r=1曝光 | E0系数和 | E025系数和 | E05系数和 | E1系数和 |','|---|---:|---:|---:|---:|---:|---:|']
    for c,v in p['schedule_coefficients'].items():lines.append('| '+c+f' | {v["presented"]} | {v["r_exposures"]} | '+' | '.join(f'{v["coefficients"][m]:g}' for m in METHODS)+' |')
    lines+=['','系数和不含组宏平均，刻意随eta改变；不与梯度/裁剪/更新贡献等同。','', '| 条件 | 样本曝光 | 非零CE系数曝光 | CE累计系数 | CE前向位置 | KL双分支前向位置 | 训练秒数 | 进程秒数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,d in done.items():
        v=d['coefficients'];co=d['forward_costs'];lines.append(f'| {m} | {sum(x["presented"] for x in v.values())} | {sum(x["nonzero_ce_coefficients"] for x in v.values())} | {sum(x["ce_coefficient_sum"] for x in v.values()):g} | {co["formal_training/ce"]["padded_positions"]} | {co["formal_training/kl_both_branches"]["padded_positions"]} | {d["training_seconds"]:.1f} | {d["elapsed_seconds"]:.1f} |')
    lines+=['',f'实际设备分配：{costs["execution"]["gpu_assignment"]}，仅GPU6/7。整轮墙钟{costs["execution"]["wall_seconds"]:.1f}秒；共享GPU进程耗时不能相加当独占GPU时间。峰值显存：'+'；'.join(f'{m}={done[m]["peak_gpu_bytes"]/2**30:.2f}GiB' for m in METHODS)+'。正式CE/KL、probe、train/dev生成、预检、关闭检查及重载成本分开保存在forward_costs.json。', '',f'完成性审计 **{audit["status"]}**：8,000次正式更新、8次真实模型临时更新，20个检查点、20次正式probe、8,400条dev与4,272条train正式生成；{audit["reload_matches"]}条重载匹配，{audit["identity_matches"]}条关闭控制/无hook/旧基线一致性匹配。底模指纹不变，probe不改变参数、优化器、梯度和RNG。','',f'E0↔V6.3 S0、E1↔V6.3 R 的五个共同检查点方向、dev token、批次边界及全部逐步更新日志是否精确复现：**{audit["endpoints_reproduction_exact"]}**。复现差异如存在，见completion_audit.json中的逐项记录，未用历史成绩填补。', '', '## 7. 结论与边界','',verdict]
    lines+=['','','', '全部规定预算和观测完成后停止，不加密eta网格、不延长训练、不调KL/裁剪/层/数据/窗口/门控。','', '## 附录与产物','', '| 条件 | train H_NO | dev H_NO | train H_macro（描述） | dev H_macro（描述） |','|---|---:|---:|---:|---:|']
    for m in METHODS:lines.append(f'| {m} | {pct(tm[m]["H_NO"]["H"])} | {pct(dm[m]["H_NO"]["H"])} | {pct(tm[m]["H_macro"])} | {pct(dm[m]["H_macro"])} |')
    lines+=['','历史K（V6.3，未重跑，不进入本轮配对统计）：train D '+damage(historical['K']['train']['H_D'])+'，dev U '+pct(historical['K']['dev']['U']['accuracy'])+'，dev NO '+damage(historical['K']['dev']['H_NO'])+'。来源及哈希见historical_reference.json。','']
    paths=[Path('experiment/configs/neurosep_v6_4_partial_distractor_repair.yaml'),Path('experiment/src/run_v6_4_partial_distractor_repair.py')]+[out/name for name in ['protocol.json','masks_weights.json','candidate.json','paired_statistics.json','train_paired_transitions.json','dev_paired_transitions.json','gradient_diagnostics.json','direction_diagnostics.json','completion_audit.json','clipping.json','forward_costs.json','historical_reference.json','analysis_registration.json']]
    for path in paths:lines.append(f'- [{path.name}]({path.resolve()})')
    text='\n'.join(lines)+'\n';(out/'report.md').write_text(text);root=Path('result_exp_V6_4_partial_distractor_repair.md');root.write_text(text)
    dump(out/'report_manifest.json',dict(files={str(x):sha(x) for x in [Path(__file__),Path('experiment/src/v6_4_statistics.py'),out/'report.md',root,out/'candidate.json',out/'paired_statistics.json',out/'completion_audit.json']},generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(verdict,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(OUT));a=ap.parse_args();main(Path(a.out))
