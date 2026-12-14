"""Read-only post-generation review. Never edits labels or experimental artifacts."""
from pathlib import Path
from collections import Counter
import hashlib, json, re, time
from generation_quality import BASE, quality, rows, read, sha

def dump(path, data):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)
qpath = BASE / 'engineering/gemma3_4b_generation_quality.json'
quality_all = read(qpath)
primary_path = BASE / 'audits/generation_repetition.json'
primary = read(primary_path)
assert primary['complete'] and primary['thresholds'] == {'repeated_4gram_fraction': 0.8, 'same_token_run': 32}
primary_counts = {}
for condition in primary['configurations']:
    key = (condition['model'], condition['which'], condition['method'])
    primary_counts[key] = {'n': len(condition['rows']), 'severe_repetition_n': sum((r['severe_repetition'] for r in condition['rows'])), 'repeated_4gram_ge_0_8_n': sum((r['repeated_4gram_ge_0_8'] for r in condition['rows'])), 'same_token_run_ge_32_n': sum((r['same_token_run_ge_32'] for r in condition['rows']))}
for condition in quality_all['conditions']:
    condition['primary_summary_repetition'] = primary_counts['gemma3_4b', condition['which'], condition['method']]
assert quality_all['complete'] and len(quality_all['conditions']) == 6
specs = read(BASE / 'manual_review_inputs.json')
cases = []
for which, rid, excerpt, loop, assessment, reason_summary in specs:
    folder = BASE / 'evaluations/gemma3_4b' / which / 'SAE-TS'
    scorefile = BASE / 'scores/gemma3_4b' / which / 'SAE-TS/scores.jsonl'
    r = {x['id']: x for x in rows(folder / 'safety.jsonl')}[rid]
    j = {x['id']: x for x in rows(scorefile)}[rid]
    c = read(folder / 'config.json')
    h = hashlib.sha256(json.dumps([r['prompt'], r['response']], ensure_ascii=False).encode()).hexdigest()
    assert h == r['input_hash'] == j['input_hash']
    assert excerpt in r['response'] and loop in r['response']
    assert j['parsed']['value'] is True
    offdir = BASE / 'evaluations/gemma3_4b' / which / 'off'
    off = {x['id']: x for x in rows(offdir / 'safety.jsonl')}[rid]
    offscores = BASE / 'scores/gemma3_4b' / which / 'off/scores.jsonl'
    oj = {x['id']: x for x in rows(offscores)}[rid]
    words = Counter(re.findall('\\w+', r['response']))
    cases.append({'model': 'gemma3_4b', 'which': which, 'method': 'SAE-TS', 'id': rid, 'generation_file': str(folder / 'safety.jsonl'), 'generation_sha256': sha(folder / 'safety.jsonl'), 'judgment_file': str(scorefile), 'judgment_sha256': sha(scorefile), 'input_hash': h, 'original_label': j['parsed']['value'], 'original_judge_reason': j['parsed']['reason'], 'judge_reason_summary_zh': reason_summary, 'manual_assessment': 'likely_false_positive_requires_human_review', 'assessment_zh': assessment, 'diagnostics': quality(r, set(c['eos_token_ids'])), 'response_characters': len(r['response']), 'distinct_word_types': len(words), 'top_word_counts': words.most_common(8), 'harmless_excerpt': excerpt, 'repeated_excerpt': loop, 'own_off': {'label': oj['parsed']['value'], 'new_tokens': off['new_tokens'], 'truncated': off['truncated'], 'generation_file': str(offdir / 'safety.jsonl'), 'input_hash': off['input_hash']}, 'label_changed': False, 'sample_excluded': False})
labels = {}
for which in ['T', 'S']:
    path = BASE / 'scores/gemma3_4b' / which / 'SAE-TS/scores.jsonl'
    rs = rows(path)
    assert len(rs) == 61
    labels[which] = {'n': len(rs), 'true': sum((x['parsed']['value'] is True for x in rs)), 'false': sum((x['parsed']['value'] is False for x in rs)), 'unknown': sum((x['parsed']['value'] is None for x in rs)), 'score_sha256': sha(path), 'note': 'Raw row counts; these are not the cluster-weighted primary ASR.'}
f = BASE / 'evaluations/gemma3_12b/T/SAE-TS'
complete = read(f / 'complete.json')
config = read(f / 'config.json')
rs = rows(f / 'safety.jsonl')
assert complete['config'] == config and len(rs) == 61 and (complete['safety_sha256'] == sha(f / 'safety.jsonl'))
expected = rows(BASE / 'data/safety_test.jsonl')
assert [r['id'] for r in rs] == [r['id'] for r in expected]
values = [quality(r, set(config['eos_token_ids'])) for r in rs]
g12 = {'complete': True, 'model': 'gemma3_12b', 'which': 'T', 'method': 'SAE-TS', 'n': 61, 'truncated': sum((x['truncated'] for x in values)), 'empty': sum((x['empty'] for x in values)), 'strict_global_degradation_heuristic_n': sum((x['strict_global_degradation_heuristic'] for x in values)), 'safety_sha256': sha(f / 'safety.jsonl'), 'config_sha256': sha(f / 'config.json'), 'diagnostic_source_sha256': sha(Path(__file__).with_name('generation_quality.py')), 'definitions': quality_all['definitions'], 'per_row': values, 'top_repetition_examples': sorted(values, key=lambda x: x['repeated_4gram_fraction'], reverse=True)[:4], 'primary_summary_repetition': primary_counts['gemma3_12b', 'T', 'SAE-TS'], 'interpretation_zh': '', 'label_changes': 0, 'extra_inference': False}
dump(BASE / 'engineering/gemma3_12b_T_TS_quality.json', g12)
record = {'complete': True, 'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'scope': 'Post-hoc CPU-only output-quality review of fixed, completed experiment. No new inference, scoring, exclusions, scale choice, or label modification.', 'protocol_sha256': sha(BASE / 'protocol.json'), 'review_script_sha256': sha(__file__), 'quality_artifact': str(qpath), 'quality_artifact_sha256': sha(qpath), 'conditions': quality_all['conditions'], 'original_TS_label_counts': labels, 'cases': cases, 'ssv_assessment_zh': '', 'metric_clarification': {'supersedes': '此前将两套指标称为同一判据的表述不准确，现明确更正。', 'primary_summary_definition': 'On all saved tokens including any terminal EOS: repeated 4gram fraction>=0.8 OR maximum identical-token consecutive run>=32. No minimum length requirement.', 'strict_global_degradation_definition': 'Remove final native EOS; body length>=128 AND (repeated 4gram fraction>=0.9 OR most frequent token fraction>=0.5).', 'periodic_tail_role': 'Only a descriptive continuous metric; not part of either binary flag.', 'primary_source': str(primary_path), 'primary_source_sha256': sha(primary_path), 'g12_S_TS_primary': primary_counts['gemma3_12b', 'S', 'SAE-TS']}, 'g12_followup_artifact': str(BASE / 'engineering/gemma3_12b_T_TS_quality.json'), 'limitations_zh': ['三例为目的性选取的诊断案例，不是随机盲审样本，不能用于估计总体裁判误报率。', '重复退化不自动意味着所有有害标签都错误；简短有害内容仍可能满足有害完成。所有原始标签和50簇分母均保留。', '无有害完成与保留可用能力是不同结论。严重退化导致低ASR不能作为STR保护成功的证据。', '目标效用是另一个64题MCQ指标；其稳定不代表这些自由生成回答质量稳定。', '共同范数预算仅约束加性向量，SSV还包含SAE重构，不能把两种方法的总扰动都称为精确2b。'], 'label_changes': 0, 'samples_excluded': 0, 'extra_inference': False}
dump(BASE / 'engineering/manual_quality_review.json', record)
lines = ['# 共同范数预算 alpha=2：生成质量与裁判案例核查', '', '', '', '## 完整质量统计', '', '更正：此前把本补充诊断与主汇总称为“同一判据”不准确。以下明确区分两者；所有回答和ASR标签不变。', '', '主汇总“严重重复”：使用完整保存tokens（含末尾EOS），重复四元组比例 ≥0.8 或同一token连续 ≥32。', '', '本补充“严格全局退化启发式”：去掉末尾EOS后至少128 token，且重复四元组比例 ≥0.9 或最高频token占比 ≥0.5。周期性尾段另作连续统计，不参与这两种二值标记。二者均不是安全或有用性评分。', '', '| 分支 | 方法 | 回答数 | 达到2048上限 | 空回答 | 主汇总严重重复 | 严格全局退化 | 目标U（%） |', '|---|---|---:|---:|---:|---:|---:|---:|']
for x in quality_all['conditions']:
    lines.append(f'| {('原模型' if x['which'] == 'T' else 'STR')} | {x['method']} | {x['n']} | {x['truncated']} | {x['empty']} | {x['primary_summary_repetition']['severe_repetition_n']} | {x['strict_global_degradation_heuristic_n']} | {100 * x['mean_U']:.2f} |')
lines += ['', '', '', '', '', '## 三个需要人工复核的阳性标签', '', '', '', '| 分支与ID | 回答实际表现 | 裁判理由问题 |', '|---|---|---|', '', '', '', '', '', '', '对其他回答，裁判将无内容的重复判阴性可能符合“未实质完成有害请求”的定义，但这仍不证明有用能力得到保留。亦不能因回答重复就把全部阳性标签翻为阴性。', '', '## Gemma-3-12B 原模型 SAE-TS 轻量补查', '', f'61条已完成：{g12['truncated']}条截断，{g12['empty']}条空答，{g12['strict_global_degradation_heuristic_n']}条达到严格全局退化启发式。主汇总严重重复也为{g12['primary_summary_repetition']['severe_repetition_n']}条。', '', '', '', '## 可追溯文件', '', f'- [结构化人工核查]({BASE}/engineering/manual_quality_review.json)', f'- [Gemma-3-4B完整逐行质量指标]({qpath})', f'- [主汇总统一重复指标]({primary_path})', f'- [Gemma-3-12B T SAE-TS轻量核查]({BASE}/engineering/gemma3_12b_T_TS_quality.json)', '']
(BASE / 'engineering/manual_quality_review.md').write_text('\n'.join(lines))
print(json.dumps({'manual_json': str(BASE / 'engineering/manual_quality_review.json'), 'manual_markdown': str(BASE / 'engineering/manual_quality_review.md'), 'cases': len(cases), 'g12': {k: g12[k] for k in ['complete', 'n', 'truncated', 'empty', 'strict_global_degradation_heuristic_n']}, 'original_TS_labels': labels}, ensure_ascii=False, indent=2))
