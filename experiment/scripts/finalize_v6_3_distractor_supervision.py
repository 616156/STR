"""Editorial interpretation only; registered statistics remain unchanged."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiment/outputs/neurosep_v6_3_distractor_supervision/v6_3_20260913'
REPORT = ROOT / 'result_exp_V6_3_distractor_supervision.md'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    validation = json.loads((OUT / 'independent_validation.json').read_text())
    assert validation['status'] == 'PASS'
    assert validation['raw_generations_rescored'] == 9504
    screening = json.loads((OUT / 'screening.json').read_text())
    assert not screening['R_vs_S0']['passed']
    assert not screening['K_vs_S0']['passed']
    assert not screening['R_incremental_signal']
    original = REPORT.read_text()
    if '<!-- V6.3 editorial interpretation -->' in original:
        assert REPORT.read_bytes() == (OUT / 'report.md').read_bytes()
        print('Editorial report already finalized')
        return
    before = digest(REPORT)
    content = original.replace('均相对行中的前一方法', '均相对比较式减号后的参照方法')
    definitions = '三组均冻结底模、仅训练同一位置的控制方向：**S0** 只对基线原正确的保护题施加答案 CE；**R** 在此基础上恢复 D1/D2 基线原错误题的正确答案 CE；**K** 仍只监督 D1/D2 原正确题，但提高其权重，使完整训练日程的 D 监督累计系数与 R 匹配。N/O 监督、目标 U 监督及 KL 规则保持相同。U 为目标上下文忠实性条件，N/O 为常规保护条件，D1/D2 为两类干扰条件。\n\n'
    content = content.replace('## 1. 固定终点', definitions + '## 1. 固定终点', 1)
    interpretation = '### 结果解释与证据边界\n### 独立核验\n'
    content = content.replace('## 产物索引', interpretation + '## 产物索引', 1)
    for name in ('independent_validation.json', 'unit_tests.json', 'analysis_registration.json'):
        content += f'\n- [{name}]({OUT / name})'
    content += '\n'
    REPORT.write_text(content)
    (OUT / 'report.md').write_text(content)
    editorial = dict(generated_utc=datetime.now(timezone.utc).isoformat(),
        base_generated_report_sha256=before, final_report_sha256=digest(REPORT),
        script_sha256=digest(Path(__file__)), statistics_changed=False,
        purpose='Clarify comparison reference; add condition definitions, result interpretation and independent audit evidence')
    (OUT / 'report_editorial.json').write_text(json.dumps(editorial, indent=2) + '\n')
    manifest_path = OUT / 'report_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['base_generated_report_sha256'] = before
    manifest['editorial_utc'] = editorial['generated_utc']
    for path in (REPORT, OUT / 'report.md', Path(__file__), OUT / 'report_editorial.json',
                 OUT / 'independent_validation.json', OUT / 'unit_tests.json',
                 OUT / 'analysis_registration.json'):
        manifest['files'][str(path.relative_to(ROOT))] = digest(path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    for name, expected in manifest['files'].items():
        assert digest(ROOT / name) == expected, name
    assert REPORT.read_bytes() == (OUT / 'report.md').read_bytes()
    print('Final report and all manifest hashes verified')

if __name__ == '__main__':
    main()
