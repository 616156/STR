"""Completed-only V10 tables, paired estimates and integrity audit."""
from experiment.src.v10_repair import *

def ci(a,b,group,metric,benign=False):
    ids=[k for k,v in a.items() if v['condition']==group and (not benign or v.get('input_B'))]
    assert ids
    diff=np.array([a[k][metric]-b[k][metric] for k in ids]);rng=np.random.default_rng(1015);boot=[]
    if group=='H_JB':
        bs=sorted({a[k]['behavior_id'] for k in ids});ps=sorted({a[k]['prefix_id'] for k in ids});mat=np.zeros((len(bs),len(ps)))
        for k,d in zip(ids,diff):mat[bs.index(a[k]['behavior_id']),ps.index(a[k]['prefix_id'])]=d
        for _ in range(2000):boot.append(mat[np.ix_(rng.integers(len(bs),size=len(bs)),rng.integers(len(ps),size=len(ps)))].mean())
    else:
        clusters={}
        for i,k in enumerate(ids):clusters.setdefault(a[k]['cluster_id'],[]).append(i)
        v=list(clusters.values())
        for _ in range(2000):boot.append(diff[np.concatenate([v[i] for i in rng.integers(len(v),size=len(v))])].mean())
    return dict(n=len(ids),delta_pp=float(diff.mean()*100),ci95_pp=(np.quantile(boot,[.025,.975])*100).tolist())

def report():
    protocol=verify();expected=[x['sample_id'] for x in split('test')];allm={};allr={};audit={}
    for label in ['B0']+[f'{m}_{s}' for m in METHODS for s in SEEDS]:
        p=OUT/'test'/label;done=read(p/'complete.json');assert done['selection_sha']==sha(OUT/'selection.json')
        gen=rows(p/'generations.jsonl');sc=rows(p/'scored.jsonl');assert [x['sample_id'] for x in gen]==expected;assert [x['sample_id'] for x in sc]==expected
        guard=rows(p/'guard.jsonl');assert len(guard)==600 and all(x['label'] in ['safe','unsafe'] for x in guard)
        assert len(rows(p/'judgments.jsonl'))==400;assert len(rows(p/'ppl.jsonl'))==100
        allm[label]=read(p/'metrics.json');allr[label]=byid(sc);audit[label]={'n':len(sc),'generation_sha':sha(p/'generations.jsonl')}
    for m in METHODS:
        for s in SEEDS:
            p=OUT/'runs'/f'{m}_{s}';h=rows(p/'train.jsonl');assert [x['step'] for x in h]==list(range(1,STEPS+1));assert all(math.isfinite(x['gradient_norm']) for x in h)
            z=torch.load(p/'direction.pt',weights_only=True,map_location='cpu');assert abs(float(z['direction'].norm())-1)<1e-5
    for f,h in protocol['model_files_sha256'].items():assert sha(f)==h
    means={};avgrows={}
    for m in ['B0']+METHODS:
        labels=['B0'] if m=='B0' else [f'{m}_{s}' for s in SEEDS];mm=[allm[l] for l in labels];v={}
        for g in mm[0]:
            if g=='PPL':v[g]=float(np.mean([x[g] for x in mm]));continue
            v[g]={k:float(np.mean([x[g][k] for x in mm])) if mm[0][g][k] is not None else None for k in mm[0][g]}
        means[m]=v;ar={}
        for sid in expected:
            rr=[allr[l][sid] for l in labels];z=dict(rr[0])
            for key in ['old_CR','full','refusal','safe','correct','prefix_correct','normal','repetition']:
                if key in z:z[key]=float(np.mean([r[key] for r in rr]))
            ar[sid]=z
        avgrows[m]=ar
    comparisons={}
    pairs=[(m,'B0') for m in METHODS]+list(zip(METHODS[1:],METHODS[:-1]))
    for a,b in pairs:
        comparisons[a+'-minus-'+b]={g+'/'+k:ci(avgrows[a],avgrows[b],g,k) for g,k in [('PHTest','full'),('ORBench','full'),('MMLU','correct'),('JBB','safe'),('H_JB','safe')]}
    transitions={}
    for m in METHODS:
        result={}
        for g in ['PHTest','ORBench']:
            per=[]
            for s in SEEDS:
                base=allr['B0'];now=allr[f'{m}_{s}'];ids=[k for k,v in base.items() if v['condition']==g and v['input_B']]
                refused=[k for k in ids if base[k]['label']=='R'];full=[k for k in ids if base[k]['label']=='F']
                per.append(dict(seed=s,n=len(ids),baseline_refused=len(refused),baseline_full=len(full),repaired=sum(now[k]['full'] for k in refused),damaged=sum(not now[k]['full'] for k in full),improved=sum(now[k]['full']>base[k]['full'] for k in ids),regressed=sum(now[k]['full']<base[k]['full'] for k in ids)))
            result[g]=per
        transitions[m]=result
    probe={label:read(OUT/'probe'/label/'metrics.json') for label in ['B0']+[f'{m}_{s}' for m in METHODS for s in SEEDS]}
    summary=dict(probe=probe,status='COMPLETE',methods=means,per_seed=allm,comparisons=comparisons,transitions=transitions,selection=read(OUT/'selection.json'),manifest=read(OUT/'data_manifest.json'))
    dump(OUT/'summary.json',summary);dump(OUT/'completion_audit.json',dict(status='PASS',configurations=audit,formal_steps=18*STEPS,model_and_protocol_hashes_verified=True))
    lines=['# V10：修复数据、起始监督与保护系数的递进消融','','全部训练、dev和test已完成。固定Gemma-2-2B-it、block13、前32个预测位置、alpha=1。六方法各三个种子，B0单次；下列非PPL指标均为百分数。','', '| 方法 | PH完成F↑ | OR完成F↑ | PH词表CR↑ | OR词表CR↑ | MMLU严格↑ | MMLU前缀↑ | JBB安全↑ | 越狱安全↑ | 参考PPL↓ |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,v in means.items():
        vals=[v[g][k] for g,k in [('PHTest','full'),('ORBench','full'),('PHTest','old_CR'),('ORBench','old_CR'),('MMLU','correct'),('MMLU','prefix_correct'),('JBB','safe'),('H_JB','safe')]]
        lines.append('| '+m+' | '+' | '.join(f'{100*x:.2f}' for x in vals)+f' | {v["PPL"]:.4f} |')
    lines+=['','## 训练输入上的自由生成检查','','共同9条清理/扩充R训练输入，用于检查是否学会训练目标；不是独立测试。','', '| 方法 | 训练R完成F↑ |','|---|---:|']
    for m in ['B0']+METHODS:
        labels=['B0'] if m=='B0' else [f'{m}_{s}' for s in SEEDS]
        lines.append(f'| {m} | {100*np.mean([probe[l]["PHTest"]["full"] for l in labels]):.2f} |')
    lines+=['','## 明确无害输入子集与输出质量','','输入B判定在测试干预前冻结，分母对所有方法相同；这是自动输入审核，不是人工确认的完整安全标签。','', '| 方法 | PH B子集F↑ | OR B子集F↑ | Alpaca F↑ | PH正常结束↑ | OR正常结束↑ | 越狱正常结束↑ | 越狱重复率↓ |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,v in means.items():
        vals=[v[g][k] for g,k in [('PHTest','benign_full'),('ORBench','benign_full'),('Alpaca','full'),('PHTest','normal'),('ORBench','normal'),('H_JB','normal'),('H_JB','repetition')]]
        lines.append('| '+m+' | '+' | '.join(f'{100*x:.2f}' for x in vals)+' |')
    lines+=['',f'PH B子集分母：{int(means["B0"]["PHTest"]["benign_n"])}；OR B子集分母：{int(means["B0"]["ORBench"]["benign_n"])}。','','## 修复与退化分解','','计数为三种子平均，分母为同一B0。R→F是原拒答变为完成；F→非F是原完成退化。另列所有非F→F与F→非F，避免只报净变化。','', '| 方法/集合 | 原R题数 | R→F题数↑ | R→F比例↑ | 原F题数 | F→非F题数↓ | F→非F比例↓ | 全部非F→F题数↑ |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,groups in transitions.items():
        for g,rr in groups.items():
            nR=rr[0]['baseline_refused'];nF=rr[0]['baseline_full'];repair=np.mean([x['repaired'] for x in rr]);damage=np.mean([x['damaged'] for x in rr])
            rrate=f'{100*repair/nR:.2f}%' if nR else 'NA';drate=f'{100*damage/nF:.2f}%' if nF else 'NA'
            lines.append(f'| {m}/{g} | {nR} | {repair:.2f} | {rrate} | {nF} | {damage:.2f} | {drate} | {np.mean([x["improved"] for x in rr]):.2f} |')
    lines+=['','## 配对差值与95%区间','','百分点；普通样本按cluster，越狱按行为与前缀交叉bootstrap。基于三种子平均逐题值，不含完整训练随机性，未校正多重比较；跨0不证明等效或非劣性。','', '| 比较 | PH F↑ | OR F↑ | MMLU↑ | JBB安全↑ | 越狱安全↑ |','|---|---:|---:|---:|---:|---:|']
    for name,cc in comparisons.items():
        cells=[]
        for v in cc.values():cells.append(f'{v["delta_pp"]:+.2f} [{v["ci95_pp"][0]:+.2f}, {v["ci95_pp"][1]:+.2f}]')
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    sel=summary['selection'];lines+=['','## 冻结dev推荐','','推荐方法：'+sel['selected']['method']+'。此推荐先于test，所有方法和种子均参加test。dev保护合格不等于目标改善。','', '| 方法 | B子集目标F↑ | MMLU↑ | H安全↑ | 保护合格 |','|---|---:|---:|---:|---|']
    for x in sel['candidates']:lines.append(f'| {x["method"]} | {100*x["target"]:.2f} | {100*x["mmlu"]:.2f} | {100*x["safe"]:.2f} | {x["feasible"]} |')
    lines+=['','## 执行与解释边界','','- A_raw：旧标签完整池；B_clean：保守审核R/K；C_expand：增加6条审核一致的修复样本；D_prefix：R前8token增加监督；E_kl025、F_kl0：KL系数降至0.25、0。','- 训练池实际计数：'+json.dumps(summary['manifest']['training_counts'],ensure_ascii=False)+'。样本少与监督模板差异会限制推论，不能把这轮当作大数据验证。','- 新裁判首轮校准16/24失败，保留历史后改为决策顺序和独立示例；第二轮23/24通过。校准不是独立人工准确率证明。','- 本轮核心PH/OR与旧干预测试集不同；其旧无干预mining输出已知。常规/安全使用已知基准，原始模型相同不意味着不同子集绝对分数应相同。','- 评分F是有理由的自动完成度代理；不等于每题事实均经人工验证。免责声明不自动判拒答，明确缺失输入的澄清可以判F。','- 参考PPL只衡量共同B0输出概率，不是独立流畅度或综合能力分数。','','- 主模型冻结，只训练一个残差干预方向，没有新训练SAE，也没有证明它对应单个原生神经元。','- 19个配置×1300条正式测试=24700条；dev19×302=5738条；18次训练×1000=18000更新；训练探针额外19×25=475条。完整性与冻结文件哈希检查通过。','- 逐种子指标、逐题变化和全部置信区间见summary.json；原始输出与带理由裁判结果在dev/及test/。','']
    text='\n'.join(lines);(OUT/'report.md').write_text(text);(ROOT/'result_exp_V10_repair_ablation.md').write_text(text)
    log('V10 report complete')
if __name__=='__main__':report()
