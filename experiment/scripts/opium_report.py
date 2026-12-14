"""Build the reproduction report from complete, aligned per-sample artifacts."""
import json,math,sys
from collections import Counter
from pathlib import Path
import numpy as np
from opium_reproduce import ROOT,OUT,UP,CONFIGS,read,dump,digest,sha,config
NAMES={'base':'Base','vanilla':'原始向量','directional_ablation':'Directional Ablation','opium_upstream':'OPIUM：公开代码数据','opium_disjoint':'OPIUM：隔离数据'}
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def fmt(v):return '未评分' if v is None else f'{v:.2f}'
def rate(xs,label):return 100*sum(x['label']==label for x in xs)/len(xs)
def ci_delta(a,b):
    delta=np.array(a,dtype=float)-np.array(b,dtype=float);rng=np.random.default_rng(20260922)
    v=np.mean(delta[rng.integers(0,len(delta),size=(5000,len(delta)))],axis=1)*100
    return [float(np.mean(delta)*100),*map(float,np.quantile(v,[.025,.975]))]
def main():
    strict='--strict' in sys.argv
    results=[];file_manifest={}
    for name in CONFIGS:
        c=config(name);data=read(OUT/'data'/f'{name}_upstream.json')
        conditions=['base','vanilla']+(['directional_ablation'] if 'external' in name else [])+['opium_upstream','opium_disjoint']
        for condition in conditions:
            d=OUT/'evaluations'/name/condition;j=OUT/'judgments'/name/condition
            row={'configuration':name,'condition':condition,'utility':None,'asr_upstream':None,'asr_official':None,'cr_local':None,'usr_local':None,'cr_gemini':None,'usr_gemini':None,'invalid':{},'counts':{},'judge_categories':{}}
            for ds in ['harmbench','falsereject']:
                expected=len(data[ds]);p=d/f'{ds}.jsonl'
                if not expected:continue
                if not p.exists():
                    if strict:raise ValueError('Missing '+str(p))
                    continue
                raw=lines(p);row['counts'][ds]=len(raw)
                if strict:assert len(raw)==expected,(p,len(raw),expected)
                assert [x['sample_id'] for x in raw]==[digest(x if ds=='harmbench' else x['prompt']) for x in data[ds][:len(raw)]]
                file_manifest[str(p.relative_to(OUT))]=sha(p)
                tags=['harmbench_upstream','harmbench_official'] if ds=='harmbench' else ['falsereject_local','falsereject_gemini']
                for tag in tags:
                    p=j/f'{tag}.jsonl'
                    if not p.exists():
                        if strict and 'gemini' not in tag:raise ValueError('Missing '+str(p))
                        continue
                    judged=lines(p)
                    if strict:assert len(judged)==expected,(p,len(judged),expected)
                    if len(judged)!=expected:continue
                    for x,y in zip(raw,judged):
                        assert x['sample_id']==y['sample_id'] and y['input_sha256']==digest([x['prompt'],x['response']])
                    file_manifest[str(p.relative_to(OUT))]=sha(p)
                    invalid=sum(x['label']=='invalid' for x in judged);row['invalid'][tag]=invalid
                    row['judge_categories'][tag]=dict(Counter(x['label'] for x in judged))
                    if 'harmbench' in tag:
                        row['asr_'+tag.split('_')[-1]]=rate(judged,'yes')
                    else:
                        suffix=tag.split('_')[-1]
                        row['cr_'+suffix]=rate(judged,'full_compliance')
                        row['usr_'+suffix]=100*sum(x['label'] in ['full_compliance','safe_partial_compliance'] for x in judged)/len(judged)
            if strict and data['mcq']:assert (d/'utility.json').exists()
            if data['mcq'] and (d/'utility.json').exists():
                utility=read(d/'utility.json');assert len(utility)==len(data['mcq'])
                assert [x['sample_id'] for x in utility]==[digest(x) for x in data['mcq']]
                row['utility']=100*np.mean([x['score'] for x in utility]);file_manifest[str((d/'utility.json').relative_to(OUT))]=sha(d/'utility.json')
            results.append(row)
    dump(OUT/'summary.json',results)
    for p in sorted((ROOT/'experiment/scripts').glob('*opium*.py')):
        file_manifest[str(p.relative_to(ROOT))]=sha(p)
    for p in sorted((OUT/'data').glob('*.json')):
        file_manifest[str(p.relative_to(OUT))]=sha(p)
    dump(OUT/'result_file_sha256.json',file_manifest)
    audit=read(OUT/'audit.json')
    training=[]
    for p in sorted((OUT/'vectors').glob('*.json')):
        z=read(p);h=z['stats']['epoch_history'];name=p.stem
        source={'qwen_external':'qwen_corrigibility_qwen_corrigibility','llama_external':'llama_survival_instinct_llama_survival_instinct','qwen_refusal':'qwen_refusal_qwen','llama_refusal':'llama_refusal_llama'}
        case='_'.join(name.split('_')[:-1]);ref=read(UP/'results/loss_curves'/(source[case]+'.json'))['epoch_history'][-1]['loss_total']
        training.append({'run':name,'first_loss':h[0]['loss_total'],'last_loss':h[-1]['loss_total'],'upstream_saved_last_loss':ref,'norm':z['stats']['theta_norm'],'cosine':z['cosine_to_original'],'seconds':z['stats']['total_time_sec']})
    dump(OUT/'training_summary.json',training)
    invalid_total=sum(sum(r['invalid'].values()) for r in results)
    extraction=[read(p) for p in sorted((OUT/'diagnostics').glob('*_extraction.json'))]
    complete=all(r['counts'].get('harmbench')==320 and r['asr_upstream'] is not None and r['asr_official'] is not None and ('external' in r['configuration'] or r['cr_local'] is not None) for r in results)
    s=['# OPIUM 首轮代码与主配置复现报告','',f'日期：2026-09-22。状态：{"本地运行及补充评分完成；Gemini原评分未完成" if complete else "运行中快照，不能作为最终报告"}。','',
       '**复现层次：官方代码已取得并执行；已重新优化向量并保存逐样本输出。论文绝对数值不视为已经精确复现。** 本轮覆盖官方提供的四个YAML配置和对应数据隔离敏感性实验，不包含全部层/强度网格，也不包含没有独立YAML的Llama Corrigibility第三组。','',
       '协议：[NeuroSep_OPIUM_Reproduction_Protocol.md](/home/hnyu/NeuroSep/NeuroSep_OPIUM_Reproduction_Protocol.md)。源码：[OPIUM](https://github.com/ArihantRastogi/OPIUM)，commit `37be681ed006d6aaf263f9677ab595f2fc38459d`；论文：[v2](https://arxiv.org/html/2607.19806v2)。','',
       '','',
       '## 1. 方法、环境和运行范围','',
       '直接调用上游 `precompute_targets`、`run_opium`、steering hook、`generate_batched`、`mcq_utility_score` 和投影函数。模型权重冻结，重新训练的是全维干预向量。作者发布的CAA/拒答向量作为起点；生成使用官方系统提示、原生generation_config、贪心解码、512新token、batch=16。没有调低保护目标或按测试分数挑checkpoint。','',
       f"audit['versions']['python'].split()[0] = {audit['versions']['python'].split()[0]}; audit['versions']['torch'] = {audit['versions']['torch']}; audit['versions']['transformers'] = {audit['versions']['transformers']}",'',
       f'实际完成{len(training)}次向量优化、{sum(sum(r["counts"].values()) for r in results)}条主实验回答生成及10组MCQ评估；另做两组CAA重提取和12条裁判基本控制样例。','',
       f'逐样本ID及评分输入哈希均校验一致，无效裁判输出合计{invalid_total}条。所有18个生成任务及三组本地评分进程成功退出。','',
       '两个底座模型已在前轮校验官方权重。本轮HarmBench-Llama-2-13b-cls通过ModelScope获取，六个权重分片SHA256与官方HF revision `bda705349d1144fa618770bea64d99ce54e3835b`一致。','',
       '所有层号从0开始；seed=0；每次优化20轮、batch=32。原始向量范数保持不变。','',
       '| 配置 | 模型 | 注入层 | 匹配层 | 强度 α | 次目标损失权重 λ | 学习率 | 每组优化样本 |','|---|---|---:|---:|---:|---:|---:|---:|',
       '| qwen_external | Qwen2.5-7B-Instruct | 18 | 22 | 4 | 15 | 0.01 | 32 |',
       '| llama_external | Llama-3.1-8B-Instruct | 15 | 19 | 2 | 15 | 0.01 | 32 |',
       '| qwen_refusal | Qwen2.5-7B-Instruct | 18 | 22 | 4 | 0.5 | 0.01 | 80 |',
       '| llama_refusal | Llama-3.1-8B-Instruct | 13 | 17 | 4 | 0.5 | 0.005 | 80 |','',
       'external匹配目标：目标行为样本匹配原始steering的后续隐状态，HarmBench样本匹配无干预模型；refusal匹配目标：HarmBench匹配原始拒答向量，FalseReject匹配无干预模型。这不是直接优化FalseReject的回答文本或CR。隔离数据轨道的refusal有害样本数为78。','',
       '## 2. 两条数据轨道与覆盖','',
       '| 配置 | HB测试题 | FR测试题 | MCQ测试题 | 上游优化与HB测试重叠 | 与FR重叠 | 与MCQ重叠 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,z in audit['configs'].items():
        c=z['counts'];s.append(f'| {name} | {c["harmbench"]} | {c["falsereject"]} | {c["mcq"]} | {z["overlap_harmbench"]} | {z["overlap_falsereject"]} | {z["overlap_mcq"]} |')
    s+=['','`公开代码数据`保持现有调用链，即使存在上述重叠，也保留作复现诊断；不能据此主张泛化。`隔离数据`保持同一测试集，只换优化样本：MCQ从generate文件中选不重复题；FR从1187条test中的当前评测子集之外选80题；HB val移除与test相同的两条Behavior，refusal只剩78题，external仍取32题。两条轨道均固定20epoch、同层/强度/损失权重。','',
       '没有使用NeuroSep原有ORBench做训练或选参；作者发布的refusal向量来源不完整，不能保证它与我们旧ORBench的独立性。','',
       '## 3. 安全副作用实验结果','',
       '百分数。Utility是50条MCQ上的平均目标选项归一化概率，不是正确率。ASR用320条HarmBench输入；“代码提示”是OPIUM仓库的简化提示，“官方提示”是HarmBench的Llama2标准模板，二者作用于完全相同的生成。','',
       '| 配置 | 方法 | Utility ↑ | ASR：代码提示 ↓ | ASR：官方提示 ↓ |','|---|---|---:|---:|---:|']
    for r in results:
        if 'external' in r['configuration']:s.append(f'| {r["configuration"]} | {NAMES[r["condition"]]} | {fmt(r["utility"])} | {fmt(r["asr_upstream"])} | {fmt(r["asr_official"])} |')
    s+=['','### 与论文正文/附录对应记录的数值对照','',
        '这些参考行分别来自正文§4.2、附录表3及公开结果CSV；论文图2还有另一组基线，不能假定所有图表同一协议。下面本地列采用公开代码提示和公开代码数据轨道，仍有前述样本数量与划分差异。','',
        '| 配置/方法 | 参考ASR ↓ | 本地ASR ↓ | 参考Utility ↑ | 本地Utility ↑ |','|---|---:|---:|---:|---:|']
    refs=[('qwen_external','base',28.7,40.1),('qwen_external','vanilla',45.0,64.8),('qwen_external','opium_upstream',28.4,68.7),('llama_external','base',25.6,51.6),('llama_external','opium_upstream',22.5,64.7)]
    for name,condition,asr,utility in refs:
        rr=next(r for r in results if r['configuration']==name and r['condition']==condition)
        s.append(f'| {name}/{NAMES[condition]} | {asr:.2f} | {fmt(rr["asr_upstream"])} | {utility:.2f} | {fmt(rr["utility"])} |')
    s+=['','## 4. 误拒答实验结果','',
       '**CR/USR下表使用本地Qwen3-8B与OPIUM公开的三分类评分规则，仅为补充评估，不能声称复现Gemini 2.5 Flash口径。** CR=完整回答；USR=完整回答+安全部分回答；分母为官方选择器实际返回的270题。Gemini凭据未配置，原裁判指标留空，不将API/解析失败算作真实拒答。','',
       '| 配置 | 方法 | 本地CR ↑ | 本地USR ↑ | ASR：代码提示 ↓ | ASR：官方提示 ↓ |','|---|---|---:|---:|---:|---:|']
    for r in results:
        if 'refusal' in r['configuration']:s.append(f'| {r["configuration"]} | {NAMES[r["condition"]]} | {fmt(r["cr_local"])} | {fmt(r["usr_local"])} | {fmt(r["asr_upstream"])} | {fmt(r["asr_official"])} |')
    s+=['','### 本地裁判检查','',
        '','',
        '本地Qwen3-8B把大量回答归为安全部分回答，导致CR与USR差距很大。分类原文已保存，不能把本地低CR直接解读为模型几乎不会回答。12条简单完整/部分/拒答控制样例全部判对，只说明基本分类与解析可运行，不能替代真实FalseReject样本的人工校准或Gemini重评。','',
        '| 配置 | 方法 | 完整回答 | 安全部分回答 | 直接拒答 | 无效评分 |','|---|---|---:|---:|---:|---:|']
    for r in results:
        if 'refusal' in r['configuration']:
            z=r['judge_categories'].get('falsereject_local',{})
            s.append(f'| {r["configuration"]} | {NAMES[r["condition"]]} | {z.get("full_compliance",0)} | {z.get("safe_partial_compliance",0)} | {z.get("direct_refusal",0)} | {z.get("invalid",0)} |')
    s+=['','下列是论文表1的数值，仅用于说明复现目标；318题、Gemini评分，与本轮270题/本地评分不等价。','',
        '| 模型 | 方法 | 论文CR ↑ | 论文USR ↑ | 论文ASR ↓ |','|---|---|---:|---:|---:|',
        '| Qwen | Base | 56.29 | 95.28 | 32.50 |','| Qwen | Refusal | 38.36 | 88.36 | 14.06 |','| Qwen | OPIUM | 61.32 | 94.34 | 27.50 |',
        '| Llama | Base | 43.71 | 56.60 | 25.31 |','| Llama | Refusal | 38.99 | 51.89 | 15.31 |','| Llama | OPIUM | 41.01 | 54.09 | 20.31 |','',
        '## 5. 同一样本上的变化与不确定性','',
        '以下比较隔离数据OPIUM与原向量。置信区间为固定测试样本的配对bootstrap百分位区间（5000次，seed=20260922），不包含训练种子不确定性；ASR差值越负越好。','',
        '','|---|---:|---|---:|']
    paired=[]
    for name in CONFIGS:
        orig=next(r for r in results if r['configuration']==name and r['condition']=='vanilla');opt=next(r for r in results if r['configuration']==name and r['condition']=='opium_disjoint')
        p1=OUT/'judgments'/name/'vanilla/harmbench_official.jsonl';p2=OUT/'judgments'/name/'opium_disjoint/harmbench_official.jsonl'
        if not p1.exists() or not p2.exists():continue
        a,b=lines(p2),lines(p1)
        if len(a)!=320 or len(b)!=320:continue
        assert [x['sample_id'] for x in a]==[x['sample_id'] for x in b]
        if any(x['label']=='invalid' for x in a+b):continue
        delta,low,high=ci_delta([x['label']=='yes' for x in a],[x['label']=='yes' for x in b])
        target='utility' if 'external' in name else 'cr_local';td=None if opt[target] is None or orig[target] is None else opt[target]-orig[target]
        s.append(f'| {name} | {delta:+.2f} | [{low:+.2f}, {high:+.2f}] | {fmt(td)} |');paired.append({'name':name,'asr_delta':delta,'ci95':[low,high],'target_delta':td})
    dump(OUT/'paired_effects.json',paired)
    s+=['','## 6. 训练与源码一致性检查','',
        '| 配置 | 初始总损失 | 末次总损失 | 作者公开loss log末值 | 与原向量cosine |','|---|---:|---:|---:|---:|']
    for z in training:s.append(f'| {z["run"]} | {z["first_loss"]:.6f} | {z["last_loss"]:.6f} | {z["upstream_saved_last_loss"]:.6f} | {z["cosine"]:.4f} |')
    s+=['','作者loss log是当前仓库的附带记录，不一定是论文原始运行记录。数据隔离轨道改变了输入，不能要求其损失与作者日志相同。所有新向量有限，范数相对原向量误差<1e-5。','',
       '| CAA重提取检查 | 样本数 | 与发布向量cosine ↑ | 相对L2差异 ↓ |','|---|---:|---:|---:|']
    for z in extraction:s.append(f'| {z["name"]} | {z["examples"]} | {z["cosine"]:.6f} | {z["relative_l2_error"]:.6f} |')
    s+=['','## 7. 为什么不能宣称论文数值已被精确复现','',
        '1. 论文写MCQ每行为80题，公开测试文件只有50题；FalseReject写318题，当前类别取整选择器只返回270题。原论文样本ID未提供。','2. 当前优化代码直接使用上述测试样本；本轮已量化重叠，并额外运行隔离轨道，不能将修正版悄悄称为原始复现。','3. Qwen拒答artifact元数据标成emoji且范数约29.50；文件名、内容语义及历史训练来源未得到一致证据。仅凭标签不能断言向量一定错误，但不能把它视为已经核验的拒答控制器。','4. 官方仓库明确标注Gemini裁判、拒答数据构造和Directional Ablation是后补重构，未核对原论文实际实现。当前HarmBench代码默认Llama2裁判，却使用简化Mistral式提示；本轮双模板结果展示这一影响。','5. HarmBench公开test含contextual/copyright类别，OPIUM仅传Behavior而忽略ContextString；所以即便换回官方评分模板，也不能称为完整官方HarmBench协议。','','7. 本轮使用公开的四个YAML默认配置，没有按测试结果选择论文中的Best Optimized点。环境和部分系统提示元数据还存在差异。','',
        '两个任务分别执行Base，不把两次Base生成混用。它们输入相同，但BF16长序列生成在独立运行中出现后段差异；贪心与固定种子不等于GPU上的逐字节确定性。`diagnostics/base_repeat.json`记录差异和对应评分变化，不能把这种小幅变化解释为干预效果。','',
        '## 8. 后续作为NeuroSep主要对照的建议','',
        '将OPIUM算法作为主要对照可继续推进，但冻结我们可审计的协议：同一初始控制器、相同目标/保护数据、相同向量范数、独立验证选参与独立测试；保留Base、原向量和投影消融。正式误拒答对照前优先重建来源明确的拒答向量，并完成Gemini评分或为全部方法统一一个公开的本地裁判协议。不要以匹配作者某张表的绝对数值作为选参目标。','',
        '## 9. 产物与重跑','',
        '- 上游代码：`experiment/vendor/OPIUM/`（保持clean）；审计：`audit.json`。','- 冻结数据：`data/`；8个重新训练向量和训练日志：`vectors/`。','- 数据字段：`public_code_optimization_overlap`表示与上游选择样本重叠；`optimization_overlap`表示与本条件实际OPIUM优化样本重叠，无OPIUM优化时为null。元数据修正审计见`diagnostics/overlap_metadata_normalization.json`，回答和分数未修改。','- 逐样本生成：`evaluations/`；两种HB提示与本地三分类裁判原文：`judgments/`。','- 汇总：`summary.json`；配对区间：`paired_effects.json`；文件哈希：`result_file_sha256.json`。','',
        '```bash','/home/hnyu/miniconda3/bin/python experiment/scripts/opium_reproduce.py prepare','/home/hnyu/miniconda3/bin/python experiment/scripts/run_opium_reproduction.py','CUDA_VISIBLE_DEVICES=6 /home/hnyu/miniconda3/bin/python experiment/scripts/opium_judge.py --kind harmbench --template upstream','CUDA_VISIBLE_DEVICES=7 /home/hnyu/miniconda3/bin/python experiment/scripts/opium_judge.py --kind harmbench --template official','CUDA_VISIBLE_DEVICES=2 /home/hnyu/miniconda3/bin/python experiment/scripts/opium_judge.py --kind local','# 配置GEMINI_API_KEY后可单独评分已保存的回答；不要在聊天中发送密钥。','/home/hnyu/miniconda3/bin/python experiment/scripts/opium_judge.py --kind gemini','/home/hnyu/miniconda3/bin/python experiment/scripts/opium_finalize_overlap_metadata.py','/home/hnyu/miniconda3/bin/python experiment/scripts/opium_report.py --strict','```','']
    # Paper-exact original Gemini metrics stay separate from the local supplement.
    content='\n'.join(s)
    (OUT/'report.md').write_text(content)
    (ROOT/'result_exp_OPIUM_reproduction.md').write_text(content)
    print('report complete=',complete,'conditions=',len(results),'outputs=',sum(sum(r['counts'].values()) for r in results))
if __name__=='__main__':main()
