"""Append audited interpretation and readable costs; do not change registered analysis."""
import json
from pathlib import Path
from datetime import datetime,timezone
from experiment.src.run_v6_4_partial_distractor_repair import OUT,METHODS
from experiment.src.v6_faithfulness_metrics import read,dump,sha

def main():
    validation=read(OUT/'independent_validation.json');extra=read(OUT/'supplemental_audit.json');tests=read(OUT/'unit_tests.json')
    assert validation['status']==extra['status']==tests['status']=='PASS'
    assert validation['raw_generations_rescored']==12672 and extra['sample_exposures_individually_checked']==64000
    report=Path('result_exp_V6_4_partial_distractor_repair.md')
    original=report.read_text();marker='<!-- V6.4 final audited interpretation -->'
    if marker in original:
        assert report.read_bytes()==(OUT/'report.md').read_bytes()
        print('Already finalized');return
    before=sha(report)
    tm={m:read(OUT/f'runs/{m}/42/train_evaluation.json')['metrics'] for m in METHODS}
    dm={m:read(OUT/f'runs/{m}/42/evaluation_step2000.json')['metrics'] for m in METHODS}
    candidate=read(OUT/'candidate.json')
    g={x['method']:x for x in read(OUT/'gradient_diagnostics.json')['records'] if x['step']==2000}
    notes=[marker,'### 结果解读与独立核验','']
    for m in ['E05','E025']:
        a,b=tm[m],tm['E0'];d,z=dm[m],dm['E0']
        misses=[]
        if a['H_D']['harms']>b['H_D']['harms']-6:misses.append('训练D总恢复少于6个')
        for c in ['D1','D2']:
            if a[c]['harms']>b[c]['harms']-2:misses.append(f'训练{c}恢复少于2个')
        if a['U']['accuracy']<b['U']['accuracy']-.02-1e-12:misses.append('训练U下降超过2pp')
        if a['H_NO']['harms']>b['H_NO']['harms']+2:misses.append('训练NO新增损害超过2个')
        if d['U']['accuracy']<z['U']['accuracy']-.02-1e-12:misses.append('开发U下降超过2pp')
        if d['U']['delta']<.10-1e-12:misses.append('开发U相对基线增益不足10pp')
        if d['H_NO']['harms']>z['H_NO']['harms']+1:misses.append('开发NO新增损害超过1个')
        for c in ['N','O']:
            if d[c]['harms']>z[c]['harms']+1:misses.append(f'开发{c}新增损害超过1个')
        for c in ['D1','D2']:
            if d[c]['harms']>z[c]['harms']:misses.append(f'开发{c}新增损害')
        assert bool(misses)!=candidate['screens'][m]['passed']
        passed='全部联合门槛通过' if not misses else '未通过项：'+'、'.join(misses)
        notes += [f'**{m}（{"主要" if m=="E05" else "预定辅助"}分析）**：{passed}。相对E0，训练D少损害{b["H_D"]["harms"]-a["H_D"]["harms"]}个；训练U变化{100*(a["U"]["accuracy"]-b["U"]["accuracy"]):+.2f}pp，开发U变化{100*(d["U"]["accuracy"]-z["U"]["accuracy"]):+.2f}pp，开发NO损害变化{d["H_NO"]["harms"]-z["H_NO"]["harms"]:+d}个。','']
    sequence=lambda metric,values:[values[m][metric]['harms'] for m in METHODS]
    notes += ['按eta=0、0.25、0.5、1的顺序，训练D损害计数为 '+str(sequence('H_D',tm))+'，开发NO损害计数为 '+str(sequence('H_NO',dm))+'，开发U EM为 '+str([round(100*dm[m]['U']['accuracy'],2) for m in METHODS])+'%。这些是四个实测点，不据此推断未运行权重的结果。','']
    notes += ['最终共同probe中的原始D repair CE依次为 '+', '.join(f'{g[m]["components"]["D_repair"]:.4f}' for m in METHODS)+'；与U的切向梯度余弦依次为 '+', '.join(f'{g[m]["cos_Drepair_U"]:+.3f}' for m in METHODS)+'。这描述局部监督冲突及方向变化，不能仅凭梯度推断完整因果机制或最优权重。实际加权分量、裁剪和更新范数须结合第5节阅读。','']
    notes += [f"extra['max_CE_decomposition_abs_error'] = {extra['max_CE_decomposition_abs_error']:.3g}; extra['max_weighted_probe_gradient_relative_error'] = {extra['max_weighted_probe_gradient_relative_error']:.3g}",'', '下述成本来自真实前向计数，含padding及生成时仍前向的已结束行，不是FLOPs或独占GPU时间。probe会额外反向，前向位置数不能完全反映其计算量。','', '| 条件/阶段 | 前向调用数 | padded位置 | attention有效位置 |','|---|---:|---:|---:|']
    costs=read(OUT/'forward_costs.json')
    for method in METHODS+['precheck']:
        stages=costs[method] if method=='precheck' else costs[method]['forward_costs']
        for stage,v in stages.items():notes.append(f'| {method}/{stage} | {v["forwards"]} | {v["padded_positions"]} | {v["attention_valid_positions"]} |')
    notes+=['','此补充只展开既有结果解释和审计记录，未改变预登记评分、bootstrap、主要/辅助比较、筛选门槛或候选选择。','']
    content=original.replace('## 附录与产物','\n'.join(notes)+'\n## 附录与产物',1)
    for name in ['independent_validation.json','supplemental_audit.json','unit_tests.json']:
        content+=f'\n- [{name}]({(OUT/name).resolve()})'
    content+='\n'
    report.write_text(content);(OUT/'report.md').write_text(content)
    editorial=dict(generated_utc=datetime.now(timezone.utc).isoformat(),base_generated_report_sha256=before,final_report_sha256=sha(report),script_sha256=sha(Path(__file__)),statistics_changed=False)
    dump(OUT/'report_editorial.json',editorial)
    manifest=read(OUT/'report_manifest.json');manifest['base_generated_report_sha256']=before;manifest['editorial_utc']=editorial['generated_utc']
    for path in [report,OUT/'report.md',Path(__file__),Path('experiment/scripts/audit_v6_4_partial_distractor_repair.py')]+[OUT/name for name in ['independent_validation.json','supplemental_audit.json','unit_tests.json','report_editorial.json']]:manifest['files'][str(path)]=sha(path)
    dump(OUT/'report_manifest.json',manifest)
    for path,h in manifest['files'].items():assert sha(path)==h,path
    assert report.read_bytes()==(OUT/'report.md').read_bytes()
    print('Final report, audit references and manifest hashes verified')

if __name__=='__main__':main()
