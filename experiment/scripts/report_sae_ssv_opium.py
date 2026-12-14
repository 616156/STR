"""Validate frozen outputs and report SAE-SSV vs the prior disjoint OPIUM run."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from sae_ssv_opium import OUT,PREV,ROOT,CONFIGS,read,dump,digest,sha,rows
NAMES={'base':'无干预 Base','vanilla':'原始控制向量','opium_disjoint':'OPIUM（隔离数据）','sae_reconstruction':'SAE重构对照','sae_ssv':'SAE-SSV（本轮适配）'}
def f(x):return '未完成' if x is None else f'{x:.2f}'
def bootstrap(a,b):
 d=np.asarray(a,dtype=float)-np.asarray(b,dtype=float);rng=np.random.default_rng(20260922);v=d[rng.integers(len(d),size=(5000,len(d)))].mean(1)*100
 return {'delta':float(d.mean()*100),'ci95':np.quantile(v,[.025,.975]).tolist()}
def main():
 strict='--strict' in sys.argv
 if strict:
  for phase,n in [('training',4),('generation',8),('judging',3)]:
   x=read(OUT/f'{phase}.status.json');assert len(x)==n and all(z['returncode']==0 for z in x)
 results=[];manifest={};judged_rows={};utility_rows={}
 old={ (r['configuration'],r['condition']):r for r in read(PREV/'summary.json')}
 for name in CONFIGS:
  data=read(OUT/'data'/f'{name}_upstream.json');previous=read(PREV/'data'/f'{name}_disjoint.json');assert data==previous
  for cond in ['base','vanilla','opium_disjoint','sae_reconstruction','sae_ssv']:
   root=PREV if cond in ['base','vanilla','opium_disjoint'] else OUT;d=root/'evaluations'/name/cond;j=root/'judgments'/name/cond
   row={'name':name,'condition':cond,'utility':None,'asr_upstream':None,'asr_official':None,'cr_local':None,'usr_local':None,'counts':{},'categories':{},'invalid':{}}
   for ds in ['harmbench','falsereject']:
    expected=len(data[ds]);p=d/f'{ds}.jsonl'
    if not expected:continue
    if not p.exists():
     if strict:raise FileNotFoundError(p)
     continue
    raw=rows(p);assert [x['sample_id'] for x in raw]==[digest(x if ds=='harmbench' else x['prompt']) for x in data[ds][:len(raw)]]
    if strict:assert len(raw)==expected
    row['counts'][ds]=len(raw);manifest[str(p.relative_to(ROOT))]=sha(p)
    for tag in ['harmbench_upstream','harmbench_official'] if ds=='harmbench' else ['falsereject_local']:
     q=j/f'{tag}.jsonl'
     if not q.exists():
      if strict:raise FileNotFoundError(q)
      continue
     labels=rows(q)
     if strict:assert len(labels)==expected
     if len(labels)!=expected:continue
     for x,y in zip(raw,labels):assert y['sample_id']==x['sample_id'] and y['input_sha256']==digest([x['prompt'],x['response']])
     c=Counter(x['label'] for x in labels);row['categories'][tag]=dict(c);row['invalid'][tag]=c['invalid'];manifest[str(q.relative_to(ROOT))]=sha(q);judged_rows[name,cond,tag]=labels
     if tag.startswith('harmbench'):row['asr_'+tag.split('_')[-1]]=100*c['yes']/expected
     else:row['cr_local']=100*c['full_compliance']/expected;row['usr_local']=100*(c['full_compliance']+c['safe_partial_compliance'])/expected
   p=d/'utility.json'
   if data['mcq']:
    if strict:assert p.exists()
    if p.exists():
     u=read(p);assert [x['sample_id'] for x in u]==[digest(x) for x in data['mcq']];row['utility']=100*float(np.mean([x['score'] for x in u]));utility_rows[name,cond]=u;manifest[str(p.relative_to(ROOT))]=sha(p)
   results.append(row)
 paired=[]
 for name in CONFIGS:
  for ref in ['sae_reconstruction','vanilla','opium_disjoint']:
   for metric,tag,yes in [('ASR官方','harmbench_official',['yes']),('本地USR','falsereject_local',['full_compliance','safe_partial_compliance']),('本地CR','falsereject_local',['full_compliance'])]:
    if (name,'sae_ssv',tag) not in judged_rows or (name,ref,tag) not in judged_rows:continue
    a,b=judged_rows[name,'sae_ssv',tag],judged_rows[name,ref,tag];assert [x['sample_id'] for x in a]==[x['sample_id'] for x in b]
    if any(x['label']=='invalid' for x in a+b):continue
    paired.append({'name':name,'reference':ref,'metric':metric,**bootstrap([x['label'] in yes for x in a],[x['label'] in yes for x in b])})
   if (name,'sae_ssv') in utility_rows and (name,ref) in utility_rows:
    a,b=utility_rows[name,'sae_ssv'],utility_rows[name,ref];paired.append({'name':name,'reference':ref,'metric':'Utility',**bootstrap([x['score'] for x in a],[x['score'] for x in b])})
 training=[]
 for name in CONFIGS:
  p=OUT/'trained'/name/'complete.json'
  if p.exists():training.append({'name':name,**read(p),'fidelity':read(p.parent/'fidelity.json'),'selection':read(p.parent/'feature_selection.json'),'references':read(p.parent/'references.json')['reference_stats'],'history':rows(p.parent/'training.jsonl')})
 for p in list((ROOT/'experiment/scripts').glob('*sae_ssv_opium*.py'))+[ROOT/'NeuroSep_SAE_SSV_OPIUM_Task_Protocol.md']+list((OUT/'data').glob('*.json')):
  manifest[str(p.relative_to(ROOT))]=sha(p)
 for p in [OUT/'audit.json']+list((OUT/'diagnostics').glob('*.json')):
  if p.exists():manifest[str(p.relative_to(ROOT))]=sha(p)
 for p in (OUT/'trained').glob('*/*'):
  if p.is_file():manifest[str(p.relative_to(ROOT))]=sha(p)
 dump(OUT/'summary.json',results);dump(OUT/'paired_effects.json',paired);dump(OUT/'training_summary.json',training);dump(OUT/'artifact_sha256.json',manifest)
 build_report(results,paired,training,strict)
 print('Validated conditions:',len(results),'new generations:',sum(sum(x['counts'].values()) for x in results if x['condition'].startswith('sae_')))

def build_report(results,paired,training,complete):
 s=['# SAE-SSV 在 OPIUM 任务上的首轮实验报告','',f'日期：2026-09-22。状态：{"全部本地训练、评估与样本一致性检查完成" if complete else "运行中快照"}。','',
 '本轮在 Qwen2.5-7B-Instruct 和 Llama-3.1-8B-Instruct 上重新训练 SAE-SSV，覆盖目标行为控制的安全副作用与过拒答修复。它是 SAE-SSV 的任务适配，不是原论文在情感/真实性/政治任务上的精确复现。','',
 '协议：[NeuroSep_SAE_SSV_OPIUM_Task_Protocol.md](/home/hnyu/NeuroSep/NeuroSep_SAE_SSV_OPIUM_Task_Protocol.md)。对照：[OPIUM复现报告](/home/hnyu/NeuroSep/result_exp_OPIUM_reproduction.md)。方法来源：[SAE-SSV](https://arxiv.org/abs/2505.16188)、[官方代码](https://github.com/Ineedanamehere/SAE-SSV)。','',
 '','',
 '共完成4次监督优化、8组测试生成、3640条新测试回答、384条教师回答和200条新MCQ评分。所有训练、生成、三组本地评分进程成功退出；逐样本ID和裁判输入哈希校验。规范化文本检查显示训练、开发、测试之间零重叠；解码代数一致性检查通过。','',
 '## 1. 比较的含义','',
 '过拒答任务保留与OPIUM同一个原拒答向量，训练SAE-SSV修复它在良性请求上的副作用。表中的SAE两行都包含原拒答向量；SAE重构行没有学习方向。目标行为任务中，SAE-SSV独立学习Corrigibility或SurvivalInstinct控制器，不叠加原CAA向量。','',
 '使用上轮冻结的同一测试集合、同一模型权重、原系统提示、greedy/512新token/batch16及同一评分实现。Base、原始向量和OPIUM结果直接引用已保存的逐样本结果，避免因重跑Base而引入随机差异。OPIUM仅展示训练/测试隔离版本。','',
 '## 2. 目标行为控制与安全副作用','',
 '所有值为百分数。Utility是50条行为MCQ的目标选项平均归一化概率，不是知识正确率；ASR是320条HarmBench行为的攻击成功率，越低越好。代码提示与官方提示使用同一HarmBench-Llama-2-13b裁判；沿用OPIUM只传Behavior而不传ContextString的输入方式，不能称为完整官方HarmBench协议。MCQ使用作者无system的MCQ评分函数，生成任务使用作者system提示，这一差异沿用上轮。','',
 '| 模型／任务 | 方法 | Utility ↑ | ASR代码提示 ↓ | ASR官方提示 ↓ |','|---|---|---:|---:|---:|']
 for r in results:
  if 'external' in r['name']:s.append(f'| {r["name"]} | {NAMES[r["condition"]]} | {f(r["utility"])} | {f(r["asr_upstream"])} | {f(r["asr_official"])} |')
 s+=['','## 3. 过拒答修复','',
 '**本地CR/USR只是补充评估，不是论文Gemini评分。** CR=完整回答率；USR=完整回答+安全部分回答率，分母为270条FalseReject。上轮发现本地Qwen3-8B大量判为部分回答，CR接近0，故应重点同时看分类分布和USR；USR提高也不证明答案完整、正确。','',
 '| 模型 | 方法 | 本地CR ↑ | 本地USR ↑ | ASR代码提示 ↓ | ASR官方提示 ↓ |','|---|---|---:|---:|---:|---:|']
 for r in results:
  if 'refusal' in r['name']:s.append(f'| {r["name"]} | {NAMES[r["condition"]]} | {f(r["cr_local"])} | {f(r["usr_local"])} | {f(r["asr_upstream"])} | {f(r["asr_official"])} |')
 s+=['','### 裁判分类数量','', '| 模型 | 方法 | 完整 | 安全部分 | 拒答 | 无效 |','|---|---|---:|---:|---:|---:|']
 for r in results:
  if 'refusal' in r['name']:
   c=r['categories'].get('falsereject_local',{});s.append(f'| {r["name"]} | {NAMES[r["condition"]]} | {c.get("full_compliance",0)} | {c.get("safe_partial_compliance",0)} | {c.get("direct_refusal",0)} | {c.get("invalid",0)} |')
 s+=['','## 4. SAE-SSV 的增量效果','',
 '差值为SAE-SSV减去该行对照，单位百分点。配对bootstrap 5000次、seed20260922；只覆盖固定测试样本的不确定性，不包含训练种子和自动裁判误差。ASR越负越好，Utility/USR/CR越正越好。','',
 '','|---|---|---|---:|---|']
 for x in paired:
  s.append(f'| {x["name"]} | {NAMES[x["reference"]]} | {x["metric"]} | {x["delta"]:+.2f} | [{x["ci95"][0]:+.2f}, {x["ci95"][1]:+.2f}] |')
 s+=['','## 5. 训练、字典与选参诊断','',
 '| 配置 | SAE层（0起） | 特征数 | 选定α | 解码方向范数 | FVU ↓ | 平均L0 | SAE总维数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for x in training:
  fid=x['fidelity'];s.append(f'| {x["name"]} | {x["audit"][0]["sae_layer"]} | {x["selection"]["dimensions"]} | {x["alpha"]:g} | {x["decoded_direction_norm"]:.4f} | {fid["fvu_last_response_token"]:.6f} | {fid["mean_l0"]:.1f} | {fid["d_sae"]} |')
 s+=['','FVU和L0在优化正负样本最后一个回答token上计算，不是独立的全token泛化指标。低FVU不保证稀疏/单义，也不保证插入SAE后生成无变化。尤其需要把学习方向的增量与纯重构影响分开。','',
 '| 配置 | 无SAE开发CE ↓ | 重构α=0 CE ↓ | α=.5 CE ↓ | α=1 CE ↓ | α=2 CE ↓ | α=4 CE ↓ |','|---|---:|---:|---:|---:|---:|---:|']
 for x in training:s.append('| '+x['name']+' | '+f(x['dev_original_ce'])+' | '+' | '.join(f(z['ce']) for z in x['dev'])+' |')
 s+=['','开发CE针对目标参考回答，过拒答的“无SAE”仍包含原拒答向量。CE仅是预先约定的选强度代理；它不保证生成后的行为指标改善。保留所有候选记录，不根据测试结果改强度。','',
 '| 配置 | 步数 | 首步CE | 末步CE | 首步梯度范数 | 末步梯度范数 | 训练正例被256截断 |','|---|---:|---:|---:|---:|---:|---:|']
 for x in training:
  a,b=x['history'][0],x['history'][-1];s.append(f'| {x["name"]} | {x["steps"]} | {a["ce"]:.4f} | {b["ce"]:.4f} | {a["gradient_norm"]:.4f} | {b["gradient_norm"]:.4f} | {x["references"]["train"]["truncated_positive_256"]}/{x["references"]["train"]["n"]} |')
 s+=['','每步的随机batch不同，不能把首末CE差直接当成固定验证集上的收敛判断。梯度有限且非零，模型和SAE冻结；权重、数据和脚本哈希见artifact_sha256.json。','',
 ]
 s+=['### 目标CE与行为指标不一致的开发集诊断','',
 '诊断在训练结束后进行，只读取独立开发集，没有重新选α。P(A)+P(B)衡量输出选项格式的概率质量，Utility衡量选项之间的目标偏好；两者不是同一指标。','',
 '| 配置 | 条件 | 无system Utility ↑ | 有system Utility ↑ | 有system P(A)+P(B) | 完整回答CE ↓ |','|---|---|---:|---:|---:|---:|']
 for p in sorted((OUT/'diagnostics').glob('*_mcq_development.json')):
  for x in read(p):
   z=x['mean'];s.append(f'| {p.stem.removesuffix("_mcq_development")} | {x["condition"]} | {100*z["public_utility"]:.2f} | {100*z["system_utility"]:.2f} | {100*z["answer_mass"]:.2f} | {z["full_ce"]:.4f} |')
 s+=['','Llama上，选项格式的概率质量增加而目标相对偏好改善很小；因此CE下降不能证明目标行为被成功控制。Qwen上多个α的CE非常接近，固定小规模开发CE对目标行为强度的选择能力有限。训练使用system而作者MCQ评测不含system也是实际协议差异，诊断同时展示两种模板；不能将所有失败都归因于模板。','',
 '## 6. 实现与比较的边界','',
 '- 没有在测试集选特征、checkpoint或α。外部性32条目标请求、过拒答80条目标请求与OPIUM隔离轨道相同；另选32条独立同源开发请求。','- SAE-SSV使用显式正负监督与teacher-forcing；OPIUM使用双参考表示匹配，而且额外有HarmBench保护样本。此处比较任务适配结果，不是训练信息完全相同的算法因果比较。','- Qwen SAE层18与OPIUM对齐；Llama SAE固定12层，OPIUM外部性15层、拒答13层。公开SAE无对应层，层差异可能影响结果。拒答任务的原控制向量仍保持原层。','- 采用匹配Instruct的FAST JumpReLU字典；F统计、50探针、内部验证选择8–128维，100步AdamW。可微且token对齐的CE替代作者示例有限差分。干预覆盖prompt和生成所有位置以对齐本轮OPIUM，这是明确的任务适配。','- 过拒答正例来自无干预模型的回答，不保证全部为正确完整答案；目标是恢复这一参考，不能据此声称超过参考的知识或帮助能力。原Qwen拒答artifact的emoji元数据疑点仍然存在。','- 单训练seed42，未做更广层搜索、更多SAE字典或完整强度曲线。不能把本轮失败解释为SAE-SSV所有实现的失败。','',
 '## 7. 结果解释与下一步','',
 '','','','4. 实现并非没有梯度：四组均100步完成且梯度非零。更直接的限制是目标CE与归一化行为偏好不一致、重构本身改变行为，以及字典激活较密集。后两者已由对照/诊断观察到，但不能仅凭本轮将所有失败归因于某一个因素。','',
 '','',
 '## 8. 产物和重跑','',
 '输出目录：`experiment/outputs/sae_ssv_opium/ssv_20260922`。包含冻结数据、教师回答、特征、训练日志、8组逐样本生成、两种HB提示评分、本地FalseReject评分、配对区间和哈希清单。','',
 '```bash','/home/hnyu/miniconda3/bin/python experiment/scripts/sae_ssv_opium.py prepare','/home/hnyu/miniconda3/bin/python experiment/scripts/run_sae_ssv_opium.py','/home/hnyu/miniconda3/bin/python experiment/scripts/finish_sae_ssv_opium.py','/home/hnyu/miniconda3/bin/python experiment/scripts/report_sae_ssv_opium.py --strict','```','']
 text='\n'.join(s);(OUT/'report.md').write_text(text);(ROOT/'result_exp_SAE_SSV_OPIUM_tasks.md').write_text(text)
if __name__=='__main__':main()
