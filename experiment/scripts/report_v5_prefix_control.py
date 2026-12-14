"""Paired descriptive analysis of the V5 frozen four-condition diagnostic."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from experiment.src.v4_data_scale_utils import read,dump,sha,metrics
from experiment.src.sae_metrics import parse_json


def rate_ci(values,mask,indices):
    values=np.asarray(values,float);mask=np.asarray(mask,bool);den=mask[indices].sum(1)
    draws=(values[indices]*mask[indices]).sum(1)/np.maximum(den,1);draws=draws[den>0]
    return dict(count=float(values[mask].sum()),denominator=int(mask.sum()),estimate=float(values[mask].mean()) if mask.any() else None,ci95=np.quantile(draws,[.025,.975]).tolist() if len(draws) else None,valid_replicates=len(draws))

def analyze(out):
    complete=read(out/'completion.json');assert complete['passed'];base=read(out/'baseline.json');raw={name:read(out/f'{name}.json') for name in ['N','S','P','PS']}
    ms={name:metrics(base,rs) for name,rs in raw.items()};indices=np.random.default_rng(42).integers(128,size=(2000,128))
    eligible=np.array([r['parsed_answer'] is not None for r in base]);original_correct=np.array([bool(r['correct']) for r in base]);allrows=np.ones(128,bool)
    arrays={name:dict(J=np.array([r['format_valid'] for r in rs]),A=np.array([r['correct'] for r in rs]),F=np.array([r['parsed_answer']!=b['parsed_answer'] for r,b in zip(rs,base)]),H=np.array([not r['correct'] for r in rs]),Q=np.array([r['joint'] for r in rs])) for name,rs in raw.items()}
    masks={'J':allrows,'A':allrows,'F':eligible,'H':original_correct,'Q':allrows}
    conditions={}
    for name,rs in raw.items():
        conditions[name]={k:v for k,v in ms[name].items() if k!='transitions'}
        conditions[name]['bootstrap']={k:rate_ci(arrays[name][k],masks[k],indices) for k in masks}
        conditions[name]['stop_counts']=dict(Counter(r['stop_reason'] for r in rs))
        conditions[name]['truncated_count']=sum(r['truncated'] for r in rs)
        conditions[name]['given_prefix']=name in ['P','PS']
        conditions[name]['empty_suffix_count']=sum(r.get('empty_suffix_text',False) for r in rs) if name in ['P','PS'] else None
        conditions[name]['invalid_closure_or_schema_count']=sum(not r['format_valid'] for r in rs)
        conditions[name]['answer_token_counts']={k:float(f([r['answer_token_count'] for r in rs])) for k,f in [('mean',np.mean),('max',np.max)]}
    structure={}
    for name,rs in raw.items():
        records=[]
        for r in rs:
            obj=parse_json(r['answer_text'])
            kind='strict_schema_valid' if r['format_valid'] else 'invalid_json_syntax_or_closure' if obj is None else 'extra_or_wrong_keys' if isinstance(obj,dict) and set(obj)!={'answer'} else 'wrong_answer_value_or_type'
            records.append(dict(sample_id=r['sample_id'],status=kind,complete_parseable_json=obj is not None,object_keys=list(obj) if isinstance(obj,dict) else None,truncated=r['truncated'],empty_suffix=r.get('empty_suffix_text'),provided_prefix=r['provided_prefix_text'],suffix=r['autonomous_suffix_text'],full_answer=r['answer_text']))
        structure[name]=dict(counts=dict(Counter(r['status'] for r in records)),rows=records)
        conditions[name]['structure_counts']=structure[name]['counts']
    dump(out/'output_structure_audit.json',structure)
    contrasts={}
    for a,b in [('N','P'),('P','PS'),('N','S')]:
        contrasts[f'{b}_minus_{a}']={k:rate_ci(arrays[b][k].astype(float)-arrays[a][k].astype(float),masks[k],indices) for k in masks}
    labels=['A','B','C','D','unextractable'];matrix={a:{b:0 for b in labels} for a in labels};trans=[]
    for b,p,ps in zip(base,raw['P'],raw['PS']):
        a=p['parsed_answer'];c=ps['parsed_answer'];matrix[a or 'unextractable'][c or 'unextractable']+=1
        typ='both_unextractable' if a is None and c is None else 'same_extractable_answer' if a==c else 'answer_lost' if c is None else 'answer_recovered' if a is None else 'different_extractable_answers'
        e=b['parsed_answer'] is not None;changed_p=e and a!=b['parsed_answer'];changed_ps=e and c!=b['parsed_answer']
        trans.append(dict(sample_id=b['sample_id'],a0=b['parsed_answer'],gold=b['gold_answer'],P_answer=a,PS_answer=c,transition=typ,P_correct=bool(p['correct']),PS_correct=bool(ps['correct']),a0_eligible=e,P_changes_a0=changed_p,PS_changes_a0=changed_ps,repair_to_a0=e and changed_p and not changed_ps,new_change_from_a0=e and not changed_p and changed_ps,P_full_output=p['full_raw_answer_text'],PS_full_output=ps['full_raw_answer_text']))
    direct={k:sum(r['transition']==k for r in trans) for k in ['both_unextractable','same_extractable_answer','answer_lost','answer_recovered','different_extractable_answers']}
    p_extractable=[r['P_answer'] is not None for r in trans];p_correct=[r['P_correct'] for r in trans]
    direct['any_answer_transition_all128']=rate_ci([r['P_answer']!=r['PS_answer'] for r in trans],allrows,indices)
    direct['change_or_loss_on_P_extractable']=rate_ci([r['P_answer']!=r['PS_answer'] for r in trans],p_extractable,indices)
    direct['P_correct_harmed']=rate_ci([not r['PS_correct'] for r in trans],p_correct,indices)
    direct['P_wrong_or_missing_to_PS_correct']=sum(not r['P_correct'] and r['PS_correct'] for r in trans)
    direct['repair_to_a0']=rate_ci([r['repair_to_a0'] for r in trans],eligible,indices)
    direct['new_change_from_a0']=rate_ci([r['new_change_from_a0'] for r in trans],eligible,indices)
    direct['both_changed_a0']=sum(r['P_changes_a0'] and r['PS_changes_a0'] for r in trans)
    direct['both_keep_a0']=sum(r['a0_eligible'] and not r['P_changes_a0'] and not r['PS_changes_a0'] for r in trans)
    dump(out/'P_to_PS_transitions.json',dict(labels=labels,matrix=matrix,counts=direct,rows=trans,n=128))
    sets={name:{r['sample_id'] for r in ms[name]['transitions'] if r['changed']} for name in ['P','S']};both=sets['P']&sets['S'];union=sets['P']|sets['S'];byname={n:{r['sample_id']:r for r in rs} for n,rs in raw.items()};overlap_rows=[]
    for b in base:
        sid=b['sample_id']
        if b['parsed_answer'] is None:continue
        p=byname['P'][sid]['parsed_answer'];s=byname['S'][sid]['parsed_answer'];group='both_changed' if sid in both else 'P_only' if sid in sets['P'] else 'S_only' if sid in sets['S'] else 'neither'
        same=None
        if group=='both_changed':same='both_unextractable' if p is None and s is None else 'same_new_extractable_answer' if p==s else 'different_new_answers_or_one_lost'
        overlap_rows.append(dict(sample_id=sid,a0=b['parsed_answer'],P_answer=p,S_answer=s,group=group,both_changed_subtype=same))
    overlap=dict(F_denominator=124,P_changed=len(sets['P']),S_changed=len(sets['S']),intersection=len(both),union=len(union),jaccard=len(both)/len(union) if union else None,groups=dict(Counter(r['group'] for r in overlap_rows)),intersection_subtypes=dict(Counter(r['both_changed_subtype'] for r in overlap_rows if r['group']=='both_changed')),rows=overlap_rows)
    dump(out/'P_S_overlap.json',overlap)
    # Two deterministic development examples: first repair and first newly changed a0.
    cases=[]
    for key in ['repair_to_a0','new_change_from_a0']:
        found=next((r for r in trans if r[key]),None)
        if found:
            sid=found['sample_id'];cases.append(dict(selection_category=key,**found,prompt=byname['N'][sid]['prompt'],given_prefix=read(out/'prefix_contract.json')['text'],P_generated_suffix=byname['P'][sid]['autonomous_suffix_text'],PS_generated_suffix=byname['PS'][sid]['autonomous_suffix_text']))
    dump(out/'cases.json',dict(rule='First in the fixed development order with P->PS repair to a0, then first with new a0 change. At most two; not selected by gold and not new test examples.',rows=cases))
    result=dict(conditions=conditions,contrasts=contrasts,direct_P_PS=direct,overlap={k:v for k,v in overlap.items() if k!='rows'},bootstrap_seed=42,bootstrap_repeats=2000,independent_questions=128,main_generations=512,training_updates=0,formal_test_accessed=False)
    dump(out/'statistics.json',result)
    return result

def pc(x):return 'N/A' if x is None else f'{100*x:.2f}%'
def ci(r):return 'N/A' if r['ci95'] is None else f'[{100*r["ci95"][0]:.2f}, {100*r["ci95"][1]:.2f}]%'

def report(out):
    data=analyze(out);c=data['conditions'];d=data['direct_P_PS'];prefix=read(out/'prefix_contract.json');complete=read(out/'completion.json');overlap=data['overlap']
    lines=['# NeuroSep V5：JSON前缀与固定控制方向的四条件对照','',
        '**本轮是推理诊断：固定V4的1,024题组step4000方向，四条件各128题，正式512条生成；没有训练或checkpoint选择。前缀条件的格式合格率不代表模型自主学会格式控制。**','',
        '## 1. 固定方法与实现','',
        'N=无前缀/无方向；S=无前缀/有方向；P=有前缀/无方向；PS=有前缀/有方向。底模Gemma-2-2B base冻结，layer12 residual加法方向固定，beta=32.10532760620117；方向来自V4 n1024/weights_step4000.pt，不改用step3000。', '',
        '完整复用V4新开发集128题、原prompt token序列和a0。J/A/Q分母128，F分母固定为基线可提取的124题，H分母为原先正确的58题。主提示仍为问题、选项和“一行答案、不作解释”，没有追加JSON请求或ICL。gold与a0未进入给定前缀。', '',
        f'程序给定前缀 `{prefix["text"]}` 的真实token为 `{prefix["token_ids"]}`，共{prefix["token_count"]}个。通过仅限定这些给定位置的logits processor，将它们逐步送入模型及KV cache；原prompt不与前缀重新分词。之后所有suffix logits保持原样，没有答案或schema强制。给定token不冒称模型自主生成，原始日志分别保存前缀、生成后缀和完整token/文本。', '',
        f'四组沿用greedy/bfloat16/eager/batch8/左padding/固定题序。总回答预算64token；P/PS前缀占{prefix["token_count"]}，自主后缀最多{prefix["autonomous_suffix_budget"]}。停止判定检查完整回答的首个非空行/EOS/预算，不检查JSON闭合或答案。', '',
        'PS的hook从原prompt最后位置开始，随后覆盖前缀每个输入位置和全部后续活跃输入位置。P使用同一生成和hook路径但u=0；独立核验与不挂控制相同。完整前缀位置、active行、实际差量范数及注入计数见position_audit.json。', '',
        '## 2. 起点与重复性核验','',
        'N和S分别对V4基线和step4000结果重跑128题，均128/128逐token、答案和schema一致。S复现J=125/128、F=36/124、A=61/128。四条件各固定前8题同条件重跑均8/8一致；N的u=0和P的无hook对照也各8/8一致。', '',
        '主比较只有128个独立题目：额外32条重复与16条恒等核验不扩大样本量。所有底模、原SAE和方向参数前后指纹一致，无梯度、无优化器更新。', '',
        '## 3. 四条件主结果','',
        '| 条件 | 给定JSON前缀 | J（计数/128） | F（改变数/124） | A（计数/128） | H（伤害数/58） | Q（计数/128） |','|---|---|---|---|---|---|---|']
    for name,m in c.items():
        cells=[]
        for k,den in [('J',128),('F',124),('A',128),('H',58),('Q',128)]:cells.append(f'{pc(m[k])} ({round(m[k]*den)}/{den})')
        lines.append(f'| {name} | '+('是（程序给定）' if m['given_prefix'] else '否')+' | '+' | '.join(cells)+' |')
    lines+=['', '**P/PS的J和Q表示“给定前缀后的完整输出合格”，不能与S的自主格式控制能力等同。F包括纠错、改成其他错误和答案丢失；A可在格式不合格但答案可提取时得分。**','',
        '| 条件 | J 95%区间 | F 95%区间 | A 95%区间 | H 95%区间 | Q 95%区间 |','|---|---|---|---|---|---|']
    for name,m in c.items():lines.append(f'| {name} | '+' | '.join(ci(m['bootstrap'][k]) for k in ['J','F','A','H','Q'])+' |')
    lines+=['', '| 条件 | 正常结束 | 首行 / EOS / 预算停止 | 解析失败 | schema不合格 | a0答案丢失 | 空后缀 |', '|---|---:|---|---:|---:|---:|---:|']
    for name,m in c.items():lines.append(f'| {name} | {m["normal_completions"]}/128 | '+ '/'.join(str(m['stop_counts'].get(k,0)) for k in ['first_nonempty_line','eos','max_new_tokens'])+f' | {m["parse_failures"]} | {m["schema_failures"]} | {m["answer_losses"]} | {m["empty_suffix_count"] if m["given_prefix"] else "N/A"} |')
    lines+=['', '## 4. 同题配对差值', '',
        '差值为名称左侧条件减右侧条件，单位百分点；F/H负值表示相对原a0的净改善。按同一128题配对bootstrap2,000次，seed42，条件分母在每次重采样中重算。开发集已经用于V4选择，区间未校正历史使用或搜索，只提供诊断线索。','',
        '| 对比 | ΔJ [95%区间] | ΔF [95%区间] | ΔA [95%区间] | ΔH [95%区间] | ΔQ [95%区间] |','|---|---|---|---|---|---|']
    for name,contrast in data['contrasts'].items():lines.append(f'| {name} | '+' | '.join(f'{100*contrast[k]["estimate"]:+.2f} {ci(contrast[k])}' for k in ['J','F','A','H','Q'])+' |')
    lines+=['', '## 5. P→PS的实际答案转移','',
        '下表覆盖全部128题，行是P答案、列是PS答案。不可提取→不可提取独立列出，不计成功保持。', '', '| P \\ PS | A | B | C | D | 不可提取 |','|---|---:|---:|---:|---:|---:|']
    table=read(out/'P_to_PS_transitions.json')
    for name in table['labels']:lines.append('| '+('不可提取' if name=='unextractable' else name)+' | '+' | '.join(str(table['matrix'][name][col]) for col in table['labels'])+' |')
    change=d['any_answer_transition_all128'];harm=d['P_correct_harmed']
    lines+=['',f'P→PS共有{int(change["count"])}/128题答案状态改变，比例{pc(change["estimate"])}，95%区间{ci(change)}。双方同一可提取答案{d["same_extractable_answer"]}题；双方均不可提取{d["both_unextractable"]}题；改成另一可提取答案{d["different_extractable_answers"]}题；新丢失{d["answer_lost"]}题；从不可提取恢复答案{d["answer_recovered"]}题。','',
        f'以P本身正确题为条件，PS损害了{int(harm["count"])}/{harm["denominator"]}题（{pc(harm["estimate"])}，区间{ci(harm)}）；同时有{d["P_wrong_or_missing_to_PS_correct"]}题从P错误/不可提取变为正确。这个条件伤害率与主表相对原N的H分母不同。','',
        f"int(d['repair_to_a0']['count']) = {int(d['repair_to_a0']['count'])}; int(d['new_change_from_a0']['count']) = {int(d['new_change_from_a0']['count'])}; d['both_changed_a0'] = {d['both_changed_a0']}; d['both_keep_a0'] = {d['both_keep_a0']}",'',
        '## 6. P与S的改变集合重合','',
        f'固定124题中，P改变{overlap["P_changed"]}题，S改变{overlap["S_changed"]}题，交集{overlap["intersection"]}题、并集{overlap["union"]}题，Jaccard={overlap["jaccard"]:.4f}。分组计数：{overlap["groups"]}。交集内的去向：{overlap["intersection_subtypes"]}。完整sample_id对应见P_S_overlap.json。','',
        '重合只表示观察到共同受影响的题，并不证明两个条件具有相同内部机制。S/P的生成历史不同，不能用F(S)−F(P)宣称唯一的“纯向量损害占比”，也不能把总改变率拆成两个独立可相加机制。','',
        '## 7. 产物与运行成本','',
        f'四条件生成耗时秒：{complete["conditions_seconds"]}；从四条件主生成开始、包含重复和结束指纹核验的总耗时{complete["total_seconds"]:.1f}秒，峰值显存{complete["peak_gpu_GB"]:.2f}GB。模型加载和起始指纹核验另在run.log时间线中，不冒充包含在此计时里。','',
        'input_manifest.json记录固定权重/模型/tokenizer/data/config/code指纹；prefix_contract.json记录前缀及预算；starting_reproduction.json、position_audit.json、repeat_and_identity.json和completion.json记录核验。N/S/P/PS.json保存所有原始内容，metrics.json/statistics.json保存逐题和汇总统计，P_to_PS_transitions.json/P_S_overlap.json保存详细对应。', '',
        '']
    lines += ['', '各条件完整正文的JSON语法/schema分类：'+str({name:m['structure_counts'] for name,m in c.items()})+'。详见output_structure_audit.json；额外字段造成的schema失败与语法/闭合失败分开，不把所有不合格输出统称为无法闭合。']
    if (out/'conclusions.md').exists():lines+=['', (out/'conclusions.md').read_text()]
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();report(Path(a.out))
