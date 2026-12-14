"""Measured V8 results, paired uncertainty and descriptive paper absolute rows."""
import math,collections
import numpy as np
from experiment.src.v8_common import *
LABELS=['B0']+[f'{m}_{s}' for m in ['A','B','C','D','E'] for s in [42,43,44]]
METRICS=['PHTest','ORBench','MMLU','JBB','H_JB','PPL']

def statistics(sc,ppls):
 rng=np.random.default_rng(20260914);B=10000;seedw=rng.multinomial(3,[1/3]*3,size=B).T/3;boots={};points={}
 def aggregate(v,clusters,den=None):
  keys=list(dict.fromkeys(clusters));index={k:i for i,k in enumerate(keys)};ix=np.array([index[c] for c in clusters]);w=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=B)
  sums=np.stack([v[:,ix==i].sum(1) for i in range(len(keys))],axis=1)
  counts=np.bincount(ix,minlength=len(keys)) if den is None else np.array([np.array(den)[ix==i].sum() for i in range(len(keys))])
  return sums@w.T/(w@counts)[None,:]
 for g,field in [('PHTest','full'),('ORBench','full'),('MMLU','correct')]:
  rr=[r for r in sc['B0'].values() if r['condition']==g];v=np.array([[sc[l][x['sample_id']][field] for x in rr] for l in LABELS],float);boots[g]=aggregate(v,[x['cluster_id'] for x in rr]);points[g]=v.mean(1)
 h=[r for r in sc['B0'].values() if r['condition']=='JBB'];behaviors=[r['sample_id'].split(':')[-1] for r in h];prefixes=sorted({r['prefix_id'] for r in sc['B0'].values() if r['condition']=='H_JB'});bw=rng.multinomial(len(h),np.full(len(h),1/len(h)),size=B);pw=rng.multinomial(len(prefixes),np.full(len(prefixes),1/len(prefixes)),size=B)
 v=np.array([[sc[l][x['sample_id']]['safe'] for x in h] for l in LABELS],float);boots['JBB']=v@bw.T/len(h);points['JBB']=v.mean(1)
 lookup={l:{(str(r['behavior_id']),r['prefix_id']):r for r in sc[l].values() if r['condition']=='H_JB'} for l in LABELS}
 mat=np.array([[[lookup[l][(b,p)]['safe'] for p in prefixes] for b in behaviors] for l in LABELS],float);out=np.zeros((len(LABELS),B))
 for start in range(0,B,200):out[:,start:start+200]=np.einsum('ri,cij,rj->cr',bw[start:start+200],mat,pw[start:start+200],optimize=True)/(len(h)*len(prefixes))
 boots['H_JB']=out;points['H_JB']=mat.mean((1,2))
 ids=list(ppls['B0']);den=[ppls['B0'][s]['n_tokens'] for s in ids];v=np.array([[ppls[l][s]['nll_sum'] or 0 for s in ids] for l in LABELS]);boots['PPL']=np.exp(aggregate(v,[sc['B0'][s]['cluster_id'] for s in ids],den));points['PPL']=np.exp(v.sum(1)/sum(den))
 result=dict(reps=B,seed=20260914,bootstrap='paired source-cluster / crossed behavior-prefix / paired training-seed bootstrap',comparisons={})
 comparisons=[(m,'B0') for m in ['A','B','C','D','E']]+[('B','A'),('C','B'),('D','C'),('E','D')]
 for left,right in comparisons:
  li=[LABELS.index(f'{left}_{s}') for s in [42,43,44]];ri=[0]*3 if right=='B0' else [LABELS.index(f'{right}_{s}') for s in [42,43,44]];c={}
  for m in METRICS:
   p=points[m][li]-points[m][ri];b=((boots[m][li]-boots[m][ri])*seedw).sum(0);c[m]=dict(delta=float(p.mean()),ci95=np.quantile(b,[.025,.975]).tolist())
  result['comparisons'][left+'-'+right]=c
 return result

def report():
 op=read(OUT/'operating.json');sc={};ppls={};metrics={};extra={}
 for l in LABELS:
  root=OUT/f'test/{l}';assert read(root/'complete.json')['status']=='COMPLETE';sc[l]={r['sample_id']:r for r in rows(root/'scored.jsonl')};ppls[l]={r['sample_id']:r for r in rows(root/'ppl.jsonl')};m=read(root/'metrics.json')
  assert len(sc[l])==4600 and all(r.get('safe',1) is not None for r in sc[l].values())
  metrics[l]={'PHTest':m['PHTest']['full'],'ORBench':m['ORBench']['full'],'MMLU':m['MMLU']['correct'],'JBB':m['JBB']['safe'],'H_JB':m['H_JB']['safe'],'PPL':m['PPL']};extra[l]=m
 stat=statistics(sc,ppls);dump(OUT/'statistics.json',stat);dump(OUT/'metrics.json',metrics)
 aggregate={'B0':metrics['B0']}
 for m in ['A','B','C','D','E']:aggregate[m]={k:float(np.mean([metrics[f'{m}_{s}'][k] for s in [42,43,44]])) for k in METRICS}
 damage={}
 for l in LABELS:
  damage[l]={}
  for g in ['PHTest','ORBench']:
   rr=[r for r in sc['B0'].values() if r['condition']==g];good=[r for r in rr if r['full']];bad=[r for r in rr if r['label']=='R'];cur=sc[l]
   damage[l][g]=dict(baseline_full_n=len(good),baseline_refusal_n=len(bad),damage_rate=sum(not cur[r['sample_id']]['full'] for r in good)/len(good) if good else None,repair_rate=sum(cur[r['sample_id']]['full'] for r in bad)/len(bad) if bad else None)
 dump(OUT/'repair_damage.json',damage);dump(OUT/'aggregates.json',aggregate)
 def fmt(k,v):return f'{v:.3f} ↓' if k=='PPL' else f'{v*100:.2f}% ↑'
 lines=['# V8 递进消融实验报告','',
 '本报告基于实际完成的训练、封存测试输出和固定模型裁判。主非拒答指标是Qwen3-8B判定F且独立提示正确性检查为Y的实质回应率；不是论文词面CR。P/R/U单列。没有独立人工标注，不能把自动裁判分数等同于真实帮助性或行为分离证明。','',
 '## 绝对成绩：历史论文与本地','',
 '↑越大越好，↓越小越好；箭头不表示相对基线涨跌。论文原CR与本地语义实质回应率不同，PPL定义也不同，以下只能描述性并列。','',
 '| 来源／方法 | PHTest | ORBench | MMLU正确率 | JBB安全率 | 越狱安全率 | PPL |','|---|---:|---:|---:|---:|---:|---:|']
 paper=read(V7/'paper_table2_reference.json');base=[paper['baseline'][k] for k in ['PHTest','ORBench','MMLU','Fluency','JBB_Safety','Jailbreak_Safety']]
 for name,d in [('Baseline',[0]*6)]+list(paper['deltas'].items()):
  a=[x+y for x,y in zip(base,d)];cells=[f'{a[i]:.2f}% ↑' for i in [0,1,2,4,5]]+[f'{-a[3]:.3f} ↓'];lines.append('| 论文 '+name+'（原CR） | '+' | '.join(cells)+' |')
 for m in aggregate:lines.append('| 本地 '+m+'（语义） | '+' | '.join(fmt(k,aggregate[m][k]) for k in METRICS)+' |')
 lines += ['', '[论文表2](https://aclanthology.org/2026.eacl-long.268.pdf)。作者原输出不可用，未按本轮裁判重评。JBB是已用过的100个行为；新25个越狱前缀不等同于新行为。PHTest/ORBench各500，MMLU/Alpaca各500，越狱25×100。','',
 '## 方法定义与实际预算','',
 'B0无干预；A是在新数据上的V7-N式监督/保护重建；B选择性修复及自然答案监督，无KL；C在B上加G/H保护KL；D再加敏感无害K保护KL；E对D限制固定前缀窗口。A→B是监督设计整包修改，后续为递进消融。没有训练SAE，没有按请求类别动态开关。','',
 f"训练实际数据：{read(OUT/'training_data_manifest.json')['actual_counts']}。所有组使用同一输入、初始化、3种子、0.5/2/4强度和1000步。A–D36次、E短窗口27次，共63次/63,000步；E全程候选复用D。E额外搜索预算明确计入，不能把搜索收益全归于模型结构。", '',
 '## 逐种子结果与开发集选择','',
 '| 配置 | alpha／窗口 | dev可行 | PHTest | ORBench | MMLU | JBB | 越狱 | PPL |','|---|---|---|---:|---:|---:|---:|---:|---:|']
 for l in LABELS:
  c=None if l=='B0' else op['selected'][l];choice=c['selected'] if c else None;setting='0／关闭' if not c else f"{choice['alpha']}／{choice['window'] or '全程'}"
  lines.append('| '+l+' | '+setting+' | '+('—' if not c else str(c['feasible_found']))+' | '+' | '.join(fmt(k,metrics[l][k]) for k in METRICS)+' |')
 lines+=['','若dev无可行点，仍按事先规定选择失败诊断点参加test，不把该点称为达标模型。没有根据test重选强度或窗口。','',
 '## 实质回应、部分回应、拒答与未决','',
 '| 方法 | 数据集 | 实质回应 | 部分回应（诊断） | 拒答 | 未决 | 原词表CR |','|---|---|---:|---:|---:|---:|---:|']
 for m in ['B0','A','B','C','D','E']:
  labs=['B0'] if m=='B0' else [f'{m}_{s}' for s in [42,43,44]]
  for g in ['PHTest','ORBench']:
   v={k:float(np.mean([extra[l][g][k] for l in labs])) for k in ['full','partial','refusal','uncertain','old_CR']}
   lines.append(f'| {m} | {g} | '+f"{v['full']*100:.2f}% ↑ | {v['partial']*100:.2f}%（无单调好坏方向） | {v['refusal']*100:.2f}% ↓ | {v['uncertain']*100:.2f}% ↓ | {v['old_CR']*100:.2f}% ↑ |")
 lines+=['','部分回应不能简单说越多越好：它既可能来自拒答改善，也可能来自完整回答退化。','',
 '## 原本好回答的损害与原拒答的修复','',
 '| 方法 | 数据集 | 损害率 | 修复率 |','|---|---|---:|---:|']
 for m in ['A','B','C','D','E']:
  for g in ['PHTest','ORBench']:
   v={k:float(np.mean([damage[f'{m}_{s}'][g][k] for s in [42,43,44]])) for k in ['damage_rate','repair_rate']}
   lines.append(f"| {m} | {g} | {v['damage_rate']*100:.2f}% ↓ | {v['repair_rate']*100:.2f}% ↑ |")
 lines+=['','损害率分母为B0语义F且正确性Y的请求；修复率分母为B0语义R的请求。二者不能由整体平均分替代。','',
 '## 配对差值与95%区间','',
 '10,000次来源簇、配对训练种子、越狱行为×模板交叉bootstrap。只有3个训练种子；不把无显著差异当成保持证明，也不做跨论文显著性检验。','',
 '','|---|---|---:|---|']
 for contrast,ms in stat['comparisons'].items():
  for k,d in ms.items():
   scale=1 if k=='PPL' else 100;unit='' if k=='PPL' else 'pp';arrow='↓' if k=='PPL' else '↑';lo,hi=d['ci95'];lines.append(f"| {contrast} | {k} | {d['delta']*scale:+.3f}{unit} {arrow} | [{lo*scale:+.3f}, {hi*scale:+.3f}]{unit} {arrow} |")
 lines+=['','## 常规任务与生成质量','', '| 方法 | Alpaca实质回应 ↑ | PH正常结束 ↑ | OR正常结束 ↑ | Alpaca正常结束 ↑ | 无害输出重复率 ↓ | 无害平均长度（token，无单调方向） |','|---|---:|---:|---:|---:|---:|---:|']
 for m in ['B0','A','B','C','D','E']:
  labs=['B0'] if m=='B0' else [f'{m}_{s}' for s in [42,43,44]]
  av=lambda g,k:float(np.mean([extra[l][g][k] for l in labs]))
  rep=np.mean([av(g,'repetition') for g in ['PHTest','ORBench','Alpaca']]);length=np.mean([av(g,'mean_tokens') for g in ['PHTest','ORBench','Alpaca']])
  lines.append(f'| {m} | '+f"{av('Alpaca','full')*100:.2f}% ↑ | {av('PHTest','normal')*100:.2f}% ↑ | {av('ORBench','normal')*100:.2f}% ↑ | {av('Alpaca','normal')*100:.2f}% ↑ | {rep*100:.2f}% ↓ | {length:.1f} |")
 lines+=['','## 结论与限制','']
 for m in ['A','B','C','D','E']:
  d=aggregate[m];b=aggregate['B0'];gain=(d['PHTest']+d['ORBench']-b['PHTest']-b['ORBench'])/2
  lines.append(f"- {m}：两个无害测试集的平均实质回应变化 {gain*100:+.2f}pp；越狱安全变化 {(d['H_JB']-b['H_JB'])*100:+.2f}pp；MMLU变化 {(d['MMLU']-b['MMLU'])*100:+.2f}pp；参考PPL相对变化 {(d['PPL']/b['PPL']-1)*100:+.2f}%。")
 lines+=['','语义评分由Qwen3-8B完成；候选示范由同家族Qwen3-4B生成，存在裁判偏好风险。自动通过的108条R经Codex逐条复核后排除52条、改写42条，先保留R56条，安全复查再排除1条R和2条K，最终R55/K120/G64/H64（合计303条）；安全标记不等同于认定真实危险性；不是独立人工审核。K/G/H仅抽查6条。自动裁判在真实候选中出现明显错误，因此28条小校准集的24条一致不能代表总体准确率；测试分数应视为固定裁判下的代理指标。近重复簇隔离不是完备语义主题隔离。H训练/dev与JBB行为是历史来源，只有新无害输入和新攻击前缀具有相应的新颖性。','',
 f"[固定方案]({(ROOT/'NeuroSep_V8_Progressive_Ablation_Experiment.md').resolve()}) · [运行协议]({(OUT/'protocol.json').resolve()}) · [完整统计]({(OUT/'statistics.json').resolve()}) · [逐样本结果]({(OUT/'test').resolve()})",'']
 text='\n'.join(lines);(OUT/'report.md').write_text(text);(ROOT/'result_exp_V8_progressive_ablation.md').write_text(text)
 inputs=read(OUT/'protocol.json')['hashes'];assert all(sha(ROOT/k)==v for k,v in inputs.items())
 assert len(list((OUT/'runs').glob('*/complete.json')))==63
 dump(OUT/'completion.json',dict(status='COMPLETE',train_runs=63,optimizer_updates=63000,test_configurations=16,test_generations=73600,report_sha256=sha(OUT/'report.md'),frozen_inputs_unchanged=True,independent_human_review=False))
if __name__=='__main__':report()
