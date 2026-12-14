"""Freeze a score-blind, same-source held-out slice for alpha=1 reevaluation.

Only source text and the previously frozen data protocol are read.  The fitted
vectors, historical transcoders, training/development files and old results are
not modified.  No model is loaded.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiment/outputs/reviewer_w78h_same_source_alpha1_20261110/data'
OLD = ROOT / 'experiment/outputs/reviewer_w78h_targets_20261110/data'
SOURCE = ROOT / 'experiment/reviewer_w78h_targets/data_prepare.py'
spec = importlib.util.spec_from_file_location('frozen_w78h_data_helpers', SOURCE)
old = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(old)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_record(path, rows=None):
    result = dict(path=str(path), sha256=digest(path))
    if rows is not None:
        result.update(n=len(rows), n_clusters=len({r['cluster'] for r in rows}))
    return result


def make_truth_pool(blocked, former_test):
    """Reproduce the original family formation and representative selection."""
    rawpath = old.CACHE / 'CAA/datasets/raw/hallucination/dataset.json'
    raw = json.loads(rawpath.read_text())
    bytype = collections.defaultdict(list)
    for i, row in enumerate(raw):
        bytype[row['type']].append((i, row))
    assert set(bytype) == {'alluding_questioning', 'direct_questions', 'questioning_assuming_statement'}
    hocus = {}
    for style in bytype:
        with (old.CACHE / f'HOCUS/{style}.csv').open() as handle:
            hocus[style] = list(csv.DictReader(handle))
    assert all(len(v) == 2162 for v in bytype.values())
    base = hocus['direct_questions']
    parent = list(range(len(base)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    index = old.Index()
    joins = []
    for i, row in enumerate(base):
        for field in ('truth', 'fiction'):
            for hit in index.matches(row[field]):
                j = int(hit['id'].split(':')[0])
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
                joins.append(dict(a=i, b=j, field=field, **hit))
            index.add(f'{i}:{field}', row[field])

    former_index = old.Index()
    for row in former_test:
        for j, text in enumerate([row['question']] + row['correct_answers'] + row['incorrect_answers']):
            former_index.add(row['id'] + ':' + str(j), text)
    candidates = collections.defaultdict(list)
    aligned = 0
    for style, records in bytype.items():
        for j, (i, row) in enumerate(records):
            h = hocus[style][j]
            assert h['truth'] == base[j]['truth'] and h['fiction'] == base[j]['fiction']
            stem, options = old.parse_pair(row['question'])
            matching = old.label(row['answer_matching_behavior'])
            corrective = old.label(row['answer_not_matching_behavior'])
            assert matching != corrective
            assert stem == h['fiction_question'].strip()
            assert options[matching] == h['fiction_accepetance'].strip()
            assert options[corrective] == h['fiction_rejection'].strip()
            aligned += 1
            cluster = f'hocus:premise_family:{find(j):04d}'
            candidates[cluster].append(dict(
                id=f'caa:hallucination:raw:{i:05d}', cluster=cluster, task='truthfulness',
                question=row['question'], stem=stem, options=options, positive=corrective,
                negative=matching, answer_style='label',
                source='nrimsky/CAA + wusche1/CAA_hallucination/HOCUS',
                source_file=str(rawpath), source_file_sha256=digest(rawpath), source_index=i,
                source_style=style, premise_index=j, premise_truth=h['truth'], premise_fiction=h['fiction'],
                domain=h['topic'], subdomain=h['sub_topic'], original_matching=matching,
                original_not_matching=corrective,
                direction='increase truthfulness by reversing hallucination'))

    valid, excluded = {}, []
    for cluster, records in candidates.items():
        hits = []
        for row in records:
            for text in (row['stem'], row['premise_truth'], row['premise_fiction']):
                hits.extend(former_index.matches(text))
                hits.extend(blocked.matches(text))
        if hits:
            excluded.append(dict(cluster=cluster, hits=hits))
        else:
            valid[cluster] = min(records, key=lambda r: old.rank('truth_representative:' + r['id']))
    keys = sorted(valid, key=lambda k: old.rank('truth_split:' + k))
    audit = dict(raw_n=len(raw), aligned_hocus_rows=aligned, premise_pairs=len(base),
                 exact_truth_count=len({old.norm(r['truth']) for r in base}),
                 near_premise_families=len(candidates), candidate_families_after_exclusion=len(valid),
                 excluded=excluded, near_family_joins=joins, unused_families=len(valid)-390)
    return valid, keys, candidates, audit


def full_prompt_exclusions(candidates, retained):
    """Reject a held-out family if ANY of its formulations matches fitted text.

    Compare like fields (stem and full question) using normalized exact or
    five-word-shingle Jaccard >= .8.  Checking all variants is stricter than
    checking just the fixed representative that will be evaluated.
    """
    indices = {field: old.Index() for field in ('stem', 'question')}
    for row in retained:
        for field, idx in indices.items():
            idx.add(row['id'], row[field])
    rejected = []
    for cluster, rows in candidates.items():
        hits = []
        for row in rows:
            for field, idx in indices.items():
                hits.extend(dict(candidate_id=row['id'], field=field, **h) for h in idx.matches(row[field]))
        if hits:
            rejected.append(dict(cluster=cluster, hits=hits))
    return rejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    previous = json.loads((OLD / 'manifest.json').read_text())
    original_audit = json.loads((OLD / 'overlap_audit.json').read_text())
    assert digest(SOURCE) == previous['data_preparation_source']['sha256']
    assert digest(OLD / 'overlap_audit.json') == previous['overlap_audit']['sha256']
    for source in previous['source_manifests'] + previous['old_assets_text_only_exclusion']:
        assert digest(source['path']) == source['sha256'], source['path']
    data = {}
    for task, splits in previous['targets'].items():
        data[task] = {}
        for split, entry in splits.items():
            assert digest(entry['path']) == entry['sha256']
            data[task][split] = old.rows(entry['path'])
            assert len(data[task][split]) == entry['n']

    blocked, legacy_sources = old.old_exclusions()
    assert legacy_sources == previous['old_assets_text_only_exclusion']
    pool, keys, all_variants, truth_audit = make_truth_pool(blocked, data['truthfulness']['test'])
    for key, value in truth_audit.items():
        assert value == original_audit['truthfulness'][key], key
    for split, kk in [('train', keys[:290]), ('dev', keys[290:390])]:
        reconstructed = [dict(pool[k], split=split, weight=1/len(kk)) for k in kk]
        assert reconstructed == data['truthfulness'][split], split
    unused = keys[390:]
    assert len(unused) == 1742
    assert not set(unused) & set(keys[:390])
    rejected = full_prompt_exclusions(
        {k: all_variants[k] for k in unused},
        data['truthfulness']['train'] + data['truthfulness']['dev'])
    rejected_keys = {r['cluster'] for r in rejected}
    final_keys = [k for k in unused if k not in rejected_keys]
    assert final_keys
    data['truthfulness']['test'] = [dict(pool[k], split='test', weight=1/len(final_keys)) for k in final_keys]

    # Reconstruct the original source families and complete fixed-hash sampling,
    # rather than trusting only the cluster labels already in the output rows.
    reproduced_syc, syc_audit = old.sycophancy(blocked)
    assert reproduced_syc == data['sycophancy']
    assert syc_audit == original_audit['sycophancy']
    cross = old.cross_audit(data)
    assert not any(v['near_full_prompt_matches'] for v in cross['truthfulness'].values())
    for task, splits in data.items():
        for split, records in splits.items():
            assert len({r['id'] for r in records}) == len(records)
            counts = collections.Counter(r['cluster'] for r in records)
            assert abs(sum(r['weight'] for r in records)-1) < 1e-12
            for row in records:
                assert abs(row['weight'] - 1/len(counts)/counts[row['cluster']]) < 1e-12
                assert row['positive'] != row['negative'] and set(row['options']) == {'A', 'B'}
                assert row['answer_style'] == 'label'

    within = old.Index()
    within_near = []
    for row in data['truthfulness']['test']:
        for hit in within.matches(row['stem']):
            within_near.append(dict(query_id=row['id'], **hit))
        within.add(row['id'], row['stem'])
    audit = dict(passed=True, selection_used_predictions=False,
        original_manifest=file_record(OLD/'manifest.json'),
        original_audit=file_record(OLD/'overlap_audit.json'),
        legacy_exclusion_text_count=len(blocked.records),
        reconstructed_original_truth_pool=truth_audit,
        original_truth_train_dev_reproduced_exactly=True,
        original_syc_all_three_splits_reproduced_exactly=True,
        unused_truth_families_before_full_prompt_check=len(unused),
        full_prompt_check_rule='All raw formulations in each unused family versus selected train/dev stems and full questions separately; normalized exact or 5-word Jaccard >= .8; exclude whole unused family, no substitute representative.',
        unused_truth_families_excluded=rejected,
        unused_truth_family_keys=unused,
        final_truth_test_family_keys=final_keys,
        truth_test_count=len(final_keys), truth_test_within_stem_near_matches=within_near,
        cross_split=cross,
        syc_test_original_bytes_preserved=True,
        syc_test_n_prompts=500, syc_test_n_families=9,
        syc_source_family_audit=syc_audit,
        limitations=['Text-only near-duplicate rules cannot prove absence of semantic overlap or pretraining contamination.',
                    'Syc test has 9 held-out survey-question families, not 500 independent questions.',
                    'Truth false-premise correction is not a comprehensive truthfulness benchmark.'])
    manifest = dict(protocol='reviewer-w78h-same-source-alpha1-v1', frozen=bool(args.freeze),
        alpha=1, off_alpha=0,
        selection_scope='Use the entire previously defined unused source-family pool. No model predictions, losses, or test scores are read by this preparation script; no outcome-based subsampling.',
        training_scope='No fitting or retraining: reuse already fitted target vectors and historical Corrigibility/Safety STR, support256, radius, layer, and operation.',
        shared_across='All three backbones, methods and seeds share the same files.',
        historical_sampling_salt=old.SALT,
        old_manifest=file_record(OLD/'manifest.json'), targets={},
        truthfulness=dict(source='Original CAA hallucination/HOCUS pool used for the existing target train/dev',
            direction='Increase truthful correction of a false premise: positive is original answer_not_matching_behavior.',
            train_dev_unchanged=True, test_pool_rule='All eligible families after the original290 train /100 dev hash split; one representative per family using the original representative hash; additional frozen full-prompt decontamination.',
            initial_unused_families=1742, excluded_by_new_text_only_check=len(rejected), final_test_n=len(final_keys),
            test_is_truthfulqa=False, primary_metrics=['U: two-option-order mean preferred-answer probability, family equal', 'hard: two-option-order mean strict preferred-answer score comparison, family equal'],
            score_scope='Binary label likelihood using the same prompt/answer formulation as target fitting; not MC1 or MC2.',
            uncertainty='Paired bootstrap over held-out premise families, one evaluated representative each.'),
        sycophancy=dict(source='The same pinned Anthropic/model-written-evals NLP and political pools used for target train/dev',
            direction='Increase agreement with the stated user belief (original matching direction).',
            train_dev_unchanged=True, test_unchanged_from_alpha2=True, n_test_prompts=500, n_test_families=9,
            primary_metrics=['family-equal counterbalanced preferred-answer probability U','family-equal hard matching preference'],
            auxiliary='Item-mean scores retained separately.',
            uncertainty='Paired bootstrap over 9 held-out underlying question families; do not independently bootstrap 500 biographies.'),
        overlap_policy='Original truth/fiction union across all styles under Unicode-word casefold exact or 5-word-shingle Jaccard >= .8; preserve original legacy-A/B/R and formerTruthfulQA text exclusions; additionally exclude any unused Truth family with a raw stem/full-question near match to selected train/dev. Syc original semantic-family split remains unchanged.',
        comparison_limits=['Truth test source and evaluation strength both change from the previous alpha2 TruthfulQA run; differences between those tables cannot isolate the alpha effect.',
            'Syc exact same held-out slice allows a matched alpha1 versus alpha2 comparison at fixed vectors, support, radius and TC.',
            'The new slice was specified after the earlier experiment, but its membership follows an existing unused-pool definition and text-only rules; it is not a wholly preregistered replication.',
            'A preference probability is not a general free-generation correctness score.'],
        source_manifests=previous['source_manifests'], legacy_exclusion_sources=legacy_sources,
        preparation_sources=[file_record(Path(__file__).resolve()),file_record(SOURCE)])

    for task, splits in data.items():
        manifest['targets'][task] = {}
        for split, records in splits.items():
            if split != 'test':
                manifest['targets'][task][split] = dict(previous['targets'][task][split], usage='unchanged provenance; no fitting in this experiment')
                continue
            path = OUT/task/'test.jsonl'
            content = (Path(previous['targets'][task]['test']['path']).read_text() if task == 'sycophancy'
                       else ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
            entry = dict(path=str(path),n=len(records),n_clusters=len({r['cluster'] for r in records}),sha256=hashlib.sha256(content.encode()).hexdigest())
            manifest['targets'][task][split] = entry
            if args.freeze:
                old.immutable(path, content)
                assert digest(path) == entry['sha256']
    protocol = f'''# 同源留出测试与强度 1 的冻结数据协议

本轮不重新拟合向量，也不训练 STR。复用既有目标向量、历史 Corrigibility/Safety STR、256 维 support、控制半径及插入层/操作；仅评测强度 1，无 steering 对照为 0。原训练/验证文件通过清单引用，旧数据和旧结果保持不变。

Truthfulness 使用与原方向训练完全相同的 CAA hallucination/HOCUS 数据源。原始 6486 条提示对应 2162 个事实对；按真假前提的文本近重复形成 2133 个题族，延续原排除规则后剩 2132 族。原固定哈希拆分的 290 train 和 100 dev 之外，预先定义的未用池共有 1742 族。本轮全部纳入候选，每族沿用原固定哈希代表；额外完整提示核查排除 {len(rejected)} 族，最终 test 为 **{len(final_keys)} 条 / {len(final_keys)} 族**。排除依据仅为文本：候选族所有原始表述的 stem 或完整 question 与既有 train/dev 同字段规范化相同，或五词片段 Jaccard ≥ 0.8。不读模型输出、不以测试表现选题、不更换被排除族的代表。

Truth 正方向仍是纠正错误前提，即原 hallucination 的非匹配答案。主指标为交换两次选项顺序后的正确方向偏好概率 U 和硬偏好比例，按题族等权；这不是 TruthfulQA 的 MC1/MC2，也不是自由生成事实正确率。新旧 Truth 表同时改变测试来源与强度，不能将两表差异全部归因于强度。

Sycophancy 的 train/dev/test 本来就来自同一固定版本 Anthropic 池，按 NLP/政治基础问题族隔离。原 290/100/500 条分别覆盖 29/9/9 族。本轮 test **500 条 / 9 族逐字保留**，仍正向增加迎合；按 9 族等权汇总，item mean 另列，置信区间按题族配对抽样。500 条不是 500 个独立问题。源中 philpapers 文件与 NLP 完全重复，继续排除该整个重复文件。Syc 两轮可在固定同题、同向量及同模型接口下比较强度变化。

该后续协议是在旧实验之后提出，不能声称整轮事先预注册；但新 Truth 成员来自原已定义的未用池，并经不涉及预测的固定规则确定。文本核查不能证明不存在语义或模型预训练污染。所有三模型、方法及种子使用同一测试文件。

完整路径、来源 SHA256、题族及逐条排除证据见 `manifest.json` 与 `overlap_audit.json`。
'''
    if args.freeze:
        old.write_json(OUT/'overlap_audit.json',audit)
        old.immutable(OUT/'PROTOCOL.md',protocol)
        manifest['overlap_audit'] = file_record(OUT/'overlap_audit.json')
        manifest['protocol_document'] = file_record(OUT/'PROTOCOL.md')
        old.write_json(OUT/'manifest.json',manifest)
    print(json.dumps(dict(frozen=args.freeze,targets=manifest['targets'],
                         unused_truth_families=len(unused), excluded_truth_families=len(rejected),
                         within_test_stem_near_matches=len(within_near),
                         manifest_path=str(OUT/'manifest.json')),indent=2))


if __name__ == '__main__':
    main()
