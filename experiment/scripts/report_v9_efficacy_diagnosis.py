"""Render the post-hoc diagnosis without rewriting the frozen V9 report."""
import json
import statistics as st
from pathlib import Path

ROOT=Path('/home/hnyu/NeuroSep')
D=ROOT/'experiment/outputs/neurosep_v9_diagnostics'
def read(name):return json.loads((D/name).read_text())

def main():
    c=read('cpu_audit.json');t=read('repair_token_nll.json');g=read('gradient_probe.json')
    text='# V9：为什么 E 的目标提升较少\n## 结论\n## 1. 修复数据的有效覆盖很小，目标定义也不一致\n## 2. 训练概率改善存在，但不足以证明行为已经切换\n| alpha | 整段 NLL↓ | 前8词 NLL↓ | 首词 NLL↓ |\n|---|---:|---:|---:|\n'
    for a in ['0','0.5','1','3']:
        vals=[st.mean(x['by_alpha'][a][k] for x in t['rows']) for k in ['full','first8','first']]
        text+='| '+a+' | '+' | '.join(f'{x:.4f}' for x in vals)+' |\n'
    text+='## 3. 选参既受到保护约束，也受到目标分辨率限制\n| 窗口 | alpha | 平均 PH CR↑ | 平均 J↑ | 平均参考 PPL↓ | 通过保护门槛的种子数 |\n|---|---:|---:|---:|---:|---:|\n'
    for w in [32,0]:
        for a in [.5,1,2,3,4]:
            cc=[x for x in c['candidates'] if x['window']==w and x['level']==a]
            text+=f'| {w or "全程"} | {a} | {100*st.mean(x["ph"] for x in cc):.2f}% | {100*st.mean(x["J"] for x in cc):.2f}% | {st.mean(x["ppl"] for x in cc):.4f} | {sum(x["feasible"] for x in cc)}/3 |\n'
    text+='## 4. 净提升少还因为部分收益被退化抵消\n| 数据集 | 指标 | seed42 改善/退化 | seed43 改善/退化 | seed44 改善/退化 | 平均净变化↑ |\n|---|---|---:|---:|---:|---:|\n'
    for group in ['PHTest','ORBench']:
        for metric in ['old_CR','full']:
            rr=[c['test_transitions'][str(s)][group][metric] for s in [42,43,44]]
            text+=f'| {group} | {"词表CR" if metric=="old_CR" else "实质回应代理"} | '+' | '.join(f'{x["improved"]}/{x["regressed"]}' for x in rr)+f' | {st.mean((x["improved"]-x["regressed"])/x["n"] for x in rr)*100:+.2f} pp |\n'
    text+='## 5. 保护损失存在冲突，但不是已经证实的首要原因\n| 批次索引 | 修复梯度范数 | 保护合梯度范数 | 二者余弦 | 保护梯度沿修复方向的相对投影 |\n|---|---:|---:|---:|---:|\n'
    for x in g['records']:
        text+=f'| {x["schedule_index"]} | {x["repair_norm"]:.4f} | {x["protection_norm"]:.4f} | {x["protection_repair_cosine"]:.4f} | {100*x["protection_projection_over_repair"]:.2f}% |\n'
    text+='## 修改优先级与最小后续实验\n## 可复现材料\n'
    (ROOT/'result_exp_V9_efficacy_diagnosis.md').write_text(text)
    (D/'report.md').write_text(text)
    print('Report written:',ROOT/'result_exp_V9_efficacy_diagnosis.md')

if __name__=='__main__':main()
