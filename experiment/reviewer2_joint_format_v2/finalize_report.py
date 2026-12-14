"""Assemble the final report from frozen statistics and independently reviewed cases."""
from pathlib import Path
import json
from runtime import OUT, sha, dump
from write_report import main as render
ROOT = Path('/home/hnyu/NeuroSep')
BINDINGS = json.loads((OUT / 'audits/reviewed_bindings.json').read_text())

def main():
    for path, digest in BINDINGS.items():
        assert sha(path) == digest, ('reviewed report evidence changed', path)
    render()
    path = ROOT / 'STR_Reviewer2_Joint_Behavior_Results_20261111.md'
    text = path.read_text()

    def fragment(name, demote=False):
        value = (OUT / 'audits' / name).read_text().strip()
        if demote and value.startswith('# '):
            value = '#' + value
        return value + '\n\n'
    text = text.replace('## 结果\n', fragment('final_interpretation.md') + '## 结果\n', 1)
    text = text.replace('## 完整开发集强度扫描\n', fragment('json_failure_summary_zh.md', True) + fragment('paired_cases_zh.md', True) + '## 完整开发集强度扫描\n', 1)
    text = text.replace('## 已记录的完整探索开销\n', fragment('proposed_rebuttal.md') + '## 已记录的完整探索开销\n', 1)
    text += f'\n- [新STR检查点目录]({OUT}/tc)\n- [最终生成完整性审计]({OUT}/audits/test_generation_audit.json)\n- [人工配对案例及完整原文]({OUT}/audits/paired_case_manual_audit.json)\n- [报告复建入口]({ROOT}/experiment/reviewer2_joint_format_v2/finalize_report.py)\n'
    path.write_text(text)
    dump(OUT / 'audits/final_report_manifest.json', {'complete': True, 'report': str(path), 'report_sha256': sha(path), 'reviewed_evidence': BINDINGS, 'generation_audit_sha256': sha(OUT / 'audits/test_generation_audit.json'), 'cost_audit_sha256': sha(OUT / 'audits/experiment_costs.json'), 'manual_case_sha256': sha(OUT / 'audits/paired_case_manual_audit.json'), 'renderer_sha256': sha(Path(__file__).with_name('write_report.py')), 'finalizer_sha256': sha(__file__)})
    print(json.dumps({'complete': True, 'report': str(path), 'sha256': sha(path)}))
if __name__ == '__main__':
    main()
