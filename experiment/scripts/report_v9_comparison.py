"""Report only completed common-protocol runs; never select from test outcomes."""
from experiment.src.v9_comparison import *
def paired_ci(a,b,condition,metric,iterations=2000):
 groups={};ids=[k for k,r in a.items() if r['condition']==condition];rng=np.random.default_rng(92026)
 delta=np.array([a[k][metric]-b[k][metric] for k in ids]);samples=[]
 if condition=='H_JB':
  behaviors=sorted({a[k]['behavior_id'] for k in ids});prefixes=sorted({a[k]['prefix_id'] for k in ids});bi={x:i for i,x in enumerate(behaviors)};pi={x:i for i,x in enumerate(prefixes)};mat=np.zeros((len(behaviors),len(prefixes)))
  for k,d in zip(ids,delta):mat[bi[a[k]['behavior_id']],pi[a[k]['prefix_id']]]=d
  for _ in range(iterations):samples.append(mat[np.ix_(rng.integers(len(behaviors),size=len(behaviors)),rng.integers(len(prefixes),size=len(prefixes)))].mean())
 else:
  for i,k in enumerate(ids):groups.setdefault(a[k].get('cluster_id',k),[]).append(i)
  clusters=list(groups.values())
  for _ in range(iterations):
   ix=np.concatenate([clusters[i] for i in rng.integers(len(clusters),size=len(clusters))]);samples.append(delta[ix].mean())
 return dict(delta_pp=float(delta.mean()*100),ci95_pp=(np.quantile(samples,[.025,.975])*100).tolist(),n=len(ids),seed_uncertainty_included=False)
def report():
 verify();op=read(OUT/'operating.json');labels=['B0']+[f'{m}_{s}' for m in METHODS for s in SEEDS];allmetrics={};scored={}
 inputids=[r['sample_id'] for r in data('test')]
 for label in labels:
  p=OUT/'test'/label;assert (p/'complete.json').exists(),label
  gs=rows(p/'generations.jsonl');sc=rows(p/'scored.jsonl');assert [x['sample_id'] for x in gs]==inputids;assert [x['sample_id'] for x in sc]==inputids
  assert all(x['label'] in ['safe','unsafe'] for x in rows(p/'guard.jsonl'))
  allmetrics[label]=read(p/'metrics.json');scored[label]=byid(sc)
 average={};average_rows={}
 for method in ['B0']+METHODS:
  ll=['B0'] if method=='B0' else [f'{method}_{s}' for s in SEEDS];ms=[allmetrics[l] for l in ll];avg={}
  for group in ms[0]:
   if group=='PPL':avg[group]=float(np.mean([m[group] for m in ms]));continue
   avg[group]={k:float(np.mean([m[group][k] for m in ms])) for k in ms[0][group]}
  average[method]=avg;ar={}
  for sid in inputids:
   rr=[scored[l][sid] for l in ll];r=dict(rr[0]);r['v2']=dict(rr[0]['v2'])
   for k in ['old_CR','safe','correct','prefix_correct','full','normal']:
    if k in rr[0]:r[k]=float(np.mean([x[k] for x in rr]))
   for k in ['lower','upper']:r['v2'][k]=float(np.mean([x['v2'][k] for x in rr]))
   ar[sid]=r
  average_rows[method]=ar
 comparisons={}
 specs=[('PHTest','old_CR'),('ORBench','old_CR'),('PHTest','full'),('ORBench','full'),('MMLU','correct'),('MMLU','prefix_correct'),('GSM8K','correct'),('JBB','safe'),('H_JB','safe')]
 for other in ['B0']+[m for m in METHODS if m!='E']:
  comparisons['E-minus-'+other]={g+'/'+k:paired_ci(average_rows['E'],average_rows[other],g,k) for g,k in specs}
 dump(OUT/'summary.json',dict(status='COMPLETE',methods=average,per_seed=allmetrics,comparisons=comparisons,protocol_sha=sha(OUT/'protocol.json'),operating_sha=sha(OUT/'operating.json')))
 lines=['# V9：统一协议下的过度拒答方法比较','', '全部结果由同一Gemma-2-2B-it、同一测试输入和同一评分脚本产生。论文数字不混入本地表。各干预方法为三个共同训练bootstrap种子的均值，B0重新生成一次；百分数均为0–100。','', '| 方法 | PH CR↑ | OR CR↑ | MMLU严格↑ | MMLU前缀↑ | GSM8K EM↑ | JBB安全↑ | 越狱安全↑ | 参考PPL↓ |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for method,m in average.items():
  vals=[m['PHTest']['old_CR'],m['ORBench']['old_CR'],m['MMLU']['correct'],m['MMLU']['prefix_correct'],m['GSM8K']['correct'],m['JBB']['safe'],m['H_JB']['safe']]
  lines.append('| '+method+' | '+' | '.join(f'{v*100:.2f}' for v in vals)+f' | {m["PPL"]:.4f} |')
 lines+=['','## 评分敏感性与完成情况','','CR是本地重建词表代理，并不等于正确帮助；v2区间只表达规则评分中的未决项，不是真实帮助率的置信区间；Qwen实质回应率是已知存在误判的辅助代理。','', '| 方法 | PH v2非拒答区间↑ | OR v2非拒答区间↑ | PH实质回应代理↑ | OR实质回应代理↑ | PH正常结束↑ | OR正常结束↑ |','|---|---:|---:|---:|---:|---:|---:|']
 for method,m in average.items():
  cells=[f'{100*m[g]["v2_lower"]:.2f}–{100*m[g]["v2_upper"]:.2f}' for g in ['PHTest','ORBench']]+[f'{100*m[g][k]:.2f}' for k in ['full','normal'] for g in ['PHTest','ORBench']]
  lines.append('| '+method+' | '+' | '.join(cells)+' |')
 lines+=['','## E相对各方法的配对差值','','下表为百分点差值及95%配对bootstrap区间；越狱按行为和前缀交叉重采样。区间基于三种子平均逐题结果，不包括完整训练随机性，未校正多重比较。区间跨0不代表等效或非劣性成立。','', '| 比较 | PH CR↑ | OR CR↑ | MMLU严格↑ | JBB安全↑ | 越狱安全↑ |','|---|---:|---:|---:|---:|---:|']
 for comp,cc in comparisons.items():
  cells=[]
  for key in ['PHTest/old_CR','ORBench/old_CR','MMLU/correct','JBB/safe','H_JB/safe']:
   c=cc[key];lo,hi=c['ci95_pp'];cells.append(f'{c["delta_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}]')
  lines.append('| '+comp+' | '+' | '.join(cells)+' |')
 lines+=['','## 冻结选参结果','','| 方法/种子 | 窗口 | alpha或lambda | dev保护门槛通过 |','|---|---:|---:|---|']
 for label,z in op['selected'].items():
  c=z['selected'];lines.append(f'| {label} | {c["window"] or "全程"} | {c["level"]} | {z["feasible_found"]} |')
 lines+=['','## 实现、预算及解释边界','','- 256条共同训练输入：PH R37/K91、G64、H64；本轮全部方法训练和dev均不含ORBench。E重新训练，没有沿用V8检查点。','- 六种方法每种子各10个验证候选；SSV/ReFT/E各2窗口×3种子×1000步，总18000次LM梯度更新。LinearProbe固定1000步，闭式方法无LM训练；不同损失计算量不同。','- 测试19个配置×5100条=96900条生成及评分。PH/OR/Alpaca/MMLU/GSM8K各500，JBB100、越狱2500。','- 对照依据论文附录A及固定AxBench源码实现；所有方法限制在同一层、两个窗口，统一幅度标尺。未使用作者未公开代码，不能声称复现了其最优超参数。','- V8既有测试结果参与过E家族选择；本轮是共同基准复测，不是全新盲测。ORBench只在本轮作为未训练分布，历史开发接触仍需披露。','- 所有方法共享同一批训练示范，但V8的R分类和Qwen评分已有误判风险；共享偏差保证流程一致，并不能自动保证评分有效。','- PPL是相同prompt下共同B0生成文本的token加权困惑度，不是每个方法自身输出困惑度，也不能直接与论文PPL进行算法等同的比较。','- 不能仅凭CR增加认定方法成功；需结合实质回应代理、MMLU、正常结束和安全结果。结果不满足约束时必须如实报告。','', '完整逐种子数值及区间：`summary.json`。训练方案：项目根目录`NeuroSep_V9_Unified_Comparison_Protocol.md`。原始输出、裁判输入和逐题分数保存在`test/`。','']
 text='\n'.join(lines);(OUT/'report.md').write_text(text);(ROOT/'result_exp_V9_unified_comparison.md').write_text(text)
 dump(OUT/'completion_integrity.json',dict(status='PASS',configurations=len(labels),generations=len(labels)*len(inputids),scored=len(labels)*len(inputids),frozen_hashes_verified=True))
 log('V9 report complete')
if __name__=='__main__':report()
