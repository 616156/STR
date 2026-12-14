"""Add fit-budget and independent calibration diagnostics to the result document.

This postprocessing script never changes experimental inputs or metric results.
"""
from pathlib import Path
import json,hashlib

ROOT=Path('/home/hnyu/NeuroSep')
BASE=ROOT/'experiment/outputs/reviewer_sae_ts_calibration_fix_20261112'
PAIR=ROOT/'experiment/outputs/reviewer_sae_str_paired_20261111'
OLD=ROOT/'experiment/outputs/reviewer_sae_baselines_20261111'
REPORT=ROOT/'STR_SAE_TS_Calibration_Fix_Results_20261112.md'
MARKER='## 校准修复与训练预算'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    summary=read(BASE/'summary.json');assert summary['complete'] and summary['checks_passed']
    original=REPORT.read_text();assert MARKER not in original
    generated_sha=sha(REPORT)
    lines=['',MARKER,'',
        '每个模型、每个原始/STR分支分别使用256个拟合方向、32个保留验证方向；每个方向生成8条、最多64个新token。方向ID、目标SAE特征、baseline、模型与STR检查点、ridge系数0.001及Equation 3保持原设置。此次没有开展50000方向训练，也没有重新训练STR。','',
        '校准沿用既有replay训练数据的前8行×128 tokens，对1016个next-token预测位置计算平均CE。旧流程的固定上限220与未复测的线性插值，被自适应倍增寻找范围、实际测量二分所替代；只有实测ΔCE在0.5±0.02内才接受，无法达到目标会报错，不将上限幅度视为校准成功。','',
        '独立审计确认全部1728个方向通过，最大绝对CE误差为0.0199662；每个最终方向又单独校准并复测。目标测试与安全测试均未用于选方向或选尺度。元数据中的bracketed=True也包括从下方进入容差范围的成功情况，实际通过判据始终是实测CE误差。','',
        '| 模型 | 分支 | 效应预测验证R²：旧 / 新 | 新模型目标特征验证R² |',
        '|---|---|---:|---:|']
    names={'gemma3_4b':'Gemma-3-4B','llama31_8b':'Llama-3.1-8B','gemma3_12b':'Gemma-3-12B'}
    sources={str(BASE/'fit_protocol.json'):sha(BASE/'fit_protocol.json'),
        str(BASE/'audits/calibration_independent.json'):sha(BASE/'audits/calibration_independent.json')}
    for model in names:
        for which in ['T','S']:
            old=(OLD if which=='T' else PAIR)/'trained'/model/'SAE-TS/regression_diagnostics.json'
            new=BASE/'trained'/model/which/'regression_diagnostics.json'
            a,b=read(old),read(new)
            lines.append(f"| {names[model]} | {'原始' if which=='T' else 'STR'} | {a['validation_r2']:.4f} / {b['validation_r2']:.4f} | {b['target_validation_r2']:.4f} |")
            sources[str(old)]=sha(old);sources[str(new)]=sha(new)
    lines+=['','这里的R²评估的是保留方向上的SAE效应预测，不是目标任务分数。新预测器六个分支的全特征验证R²均为负值，说明校准达标并未同时解决小预算效应估计不可靠的问题；不能仅凭校准通过推断steering有效，也不能从这轮试验确定增加方向数量必然足够解决问题。','']
    REPORT.write_text(original+'\n'.join(lines))
    auditpath=BASE/'audits/summary_integrity.json';audit=read(auditpath)
    audit.update(report_before_diagnostics_sha256=generated_sha,report_sha256=sha(REPORT),
        diagnostics_append_source_sha256=sha(Path(__file__)),diagnostics_source_sha256=sources)
    auditpath.write_text(json.dumps(audit,indent=2)+'\n')
    print(str(REPORT),sha(REPORT))

if __name__=='__main__':main()
