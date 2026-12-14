"""Result-specific interpretation and independent audit notes; no metric changes."""
from pathlib import Path
import time
from experiment.src.run_v6_2_repair_pressure import OUT
from experiment.src.v6_faithfulness_metrics import read,dump,sha

def main(out=OUT):
    assert read(out/'independent_validation.json')['status']=='PASS'
    text=(out/'report.md').read_text()
    if '点估计通过与机制证据需要区分' in text:return
    before=sha(out/'report.md');p=read(out/'protocol.json');gr=read(out/'gradient_diagnostics.json')['records'];sf=read(out/'paired_statistics.json')['metrics']['H_NO']['contrasts']['S-F'];sw=read(out/'paired_statistics.json')['metrics']['H_NO']['contrasts']['S-W']
    assert sf['ci95'][1]<0 and sw['ci95'][0]<0 and sw['ci95'][1]==0
    fg=[x for x in gr if x['method']=='F'];assert all(g['cos_repair_keep_plus_K']>0 for g in fg)
    detail=''
    detail+='机制上，F 末步 cos(U,repair)=−0.6310，比 cos(U,keep)=−0.2117 更负；但 cos(repair,keep+KL)=+0.3542，且 F 的五个保存点这个夹角均为正。这提示该探针上 repair 与目标 U 有较强局部冲突，却没有显示 repair 与 keep+KL 直接对抗。S 的共同 keep 损失（0.15146→0.18609）和 KL（0.13973→0.15971）都没有相对 F 下降；训练 N/O 损害也仍为 11/230。故不能把开发集收益简单解释为“纠错梯度与保持梯度冲突被消除”或“训练保持已改善并泛化”。本轮支持的是当前开发集常规保护上的行为信号，具体因果机制仍未确定。\n\n'
    anchor='首要干扰限制：';assert anchor in text;text=text.replace(anchor,detail+anchor,1)
    extra='训练题上的干扰代价更明显：S 相对 F 的 D1 损害从 2/16 升至 10/16，D2 从 6/40 升至 13/40；W 同样升至 9/16、12/40。这些训练题仅是诊断，不是独立验证，但说明干扰保持退化并非只出现在开发题。开发 D1 三组均损害 2/2，不能把 S 没有进一步增加该计数当成保持成功。\n\n'
    anchor='目标效能与纠错收益的实际取舍：';text=text.replace(anchor,extra+anchor,1);text=text.replace('目标效能与纠错收益的实际取舍：\n-','目标效能与纠错收益的实际取舍：\n\n-')
    notes=f'固定模型与更新：Gemma-2-2B-it，revision `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`，BF16/eager；冻结全部底模参数，只训练 `model.layers[12]` 输出处的 2,304 维 FP32 单位方向。beta={p["beta"]:.12f}；CE/KL 受控分支均为倍率 2，KL 基线始终倍率 0。AdamW 与 1e−3→1e−4 余弦学习率、裁剪/范数投影沿用 V6.1。原初始化、输入、r/q、权重、probe、schedule 和代码哈希均已注册。\n\n'
    notes+='独立核验 `independent_validation.json` 为 PASS：从 9,504 条原始回答重新计算严格 EM/F1/规范化答案，核对全部提示词 token、冻结基线批次边界和结束状态；F 的全部 2,000 次更新 loss、梯度范数、方向更新范数与 V6.1 D 逐步完全一致。5 项统计/更新回归测试通过；更新单测只使用二维 CPU 玩具参数，不计入真实模型预检或实验。\n\n'
    anchor='完成审计：';assert anchor in text;text=text.replace(anchor,notes+anchor,1)
    for name in ['independent_validation.json','unit_tests.json','analysis_registration.json','precheck/hook_kl.json']:
        text+=f'- [{name}]({(out/name).resolve()})\n'
    (out/'report.md').write_text(text);Path('result_exp_V6_2_repair_pressure.md').write_text(text)
    dump(out/'report_editorial.json',dict(base_report_sha256=before,final_report_sha256=sha(out/'report.md'),statistics_changed=False,purpose='Post-run interpretation, methodological limitations, and independent validation notes',script_sha256=sha(__file__),generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    manifest=read(out/'report_manifest.json');manifest['base_generated_report_sha256']=before
    manifest['files'].update({str(x):sha(x) for x in [Path(__file__),out/'report.md',Path('result_exp_V6_2_repair_pressure.md'),out/'independent_validation.json',out/'report_editorial.json']});dump(out/'report_manifest.json',manifest)
    print('Final report written:',Path('result_exp_V6_2_repair_pressure.md').resolve())
if __name__=='__main__':main()
