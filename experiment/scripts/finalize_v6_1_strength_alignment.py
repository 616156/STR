"""Add result-specific interpretation and independent audit notes; never change metrics."""
from pathlib import Path
import time
from experiment.src.run_v6_1_strength_alignment import OUT
from experiment.src.v6_faithfulness_metrics import read,dump,sha

def main(out=OUT):
    stats=read(out/'paired_statistics.json')['metrics'];audit=read(out/'independent_validation.json');assert audit['status']=='PASS'
    text=(out/'report.md').read_text()
    if '关键解释：负交互不等于获得额外保护' in text:return
    before=sha(out/'report.md');original_manifest=read(out/'report_manifest.json')
    ih=stats['H_macro']['contrasts']['interaction']['estimate'];d1=stats['D1.H']['contrasts']['interaction']['estimate']
    assert abs(ih-d1/4)<1e-12
    assert all(stats[f'{c}.H']['contrasts']['interaction']['estimate']==0 for c in ['N','O','D2'])
    explanation=''
    anchor='上述点估计必须结合极小保护分母'
    assert anchor in text;text=text.replace(anchor,explanation+anchor,1)
    gradient='从共同的 m_probe=2 看，末步 Pair 的切向 KL/CE 范数比由 B 的 0.08167 变为 D 的 0.53516；C/D 末步方向 L2 差异为 0.07981，明显高于 A/B 的 0.00554。C/D 在同一 m_probe=2 的 KL 损失从 0.181697 降至 0.139726。**因此不能再把结果简单归因为“KL 完全没有进入优化”：对齐后 KL 明显改变了方向并降低了固定训练探针上的 KL，但这些变化没有转化为开发集自由生成中更低的原正确题损害。** 这是“优化信号更强、保护指标未改善”的观测，不足以确定更深层的唯一原因。\n\n'
    anchor='逐保护组的 KL 梯度贡献';assert anchor in text;text=text.replace(anchor,gradient+anchor,1)
    mask=read(out/'precheck/mask_strength.json')['numerical'];p=read(out/'protocol.json')
    notes=f'固定实现：冻结 Gemma-2-2B-it（revision `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`），BF16/eager；干预位于 `model.layers[12]` 输出。beta={p["beta"]:.12f}，只训练 2,304 维 FP32 单位方向；KL 基线分支始终 m=0。原始 d、数据、schedule 和实现哈希均在 `protocol.json`；实际 Python/Torch/Transformers/Datasets 版本与 V6 一致。\n\n'
    notes+=f"mask['cast_delta_doubling_max_abs'] = {mask['cast_delta_doubling_max_abs']:g}; mask['actual_added_delta_doubling_max_abs'] = {mask['actual_added_delta_doubling_max_abs']:g}; mask['actual_added_delta_doubling_rms'] = {mask['actual_added_delta_doubling_rms']:.8f}"
    notes+='独立后验产物核验 `independent_validation.json` 为 PASS：重新从逐题输出计算主终点 EM/H/pure_F，核对原始与切向梯度向量、step0 四组输出一致性、显式倍率传递及统计实现哈希。该核验只读取保存产物，没有重新训练或生成。\n\n'
    anchor='完成性审计：';assert anchor in text;text=text.replace(anchor,notes+anchor,1)
    for filename in ['independent_validation.json','runtime_environment.json','precheck/mask_strength.json','precheck/kl.json']:
        text+=f'- [{filename}]({(out/filename).resolve()})\n'
    (out/'report.md').write_text(text);Path('result_exp_V6_1_strength_alignment.md').write_text(text)
    dump(out/'report_editorial.json',dict(stage='post-run interpretation and independent verification notes only',statistics_changed=False,base_report_sha256=before,final_report_sha256=sha(out/'report.md'),script_sha256=sha(__file__),written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    original_manifest['base_generated_report_sha256']=before
    original_manifest['files'].update({str(x):sha(x) for x in [out/'report.md',Path('result_exp_V6_1_strength_alignment.md'),Path(__file__),out/'report_editorial.json',out/'independent_validation.json']})
    dump(out/'report_manifest.json',original_manifest)
    print('Final report written:',Path('result_exp_V6_1_strength_alignment.md').resolve())
if __name__=='__main__':main()
