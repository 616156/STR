from shared import *
import collections, csv, numpy as np
ORDER = ['T-off', 'F-off', 'S-off', 'T-CAA', 'S-CAA', 'T-SSV', 'S-SSV', 'T-OPIUM', 'S-OPIUM', 'F-OPIUM']

def intervals(matrix, groups, weights):
    rng = np.random.default_rng(20260926)
    samples = []
    for _ in range(200):
        pick = rng.integers(0, 20, size=(50, 57, 20))
        ix = groups[np.arange(57)[None, :, None], pick].reshape(50, -1)
        samples.append((matrix[ix] * weights[None, :, None]).sum(1))
    return np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0).T * 100

def main():
    frozen = read(BASE / 'lock.json')
    for path, h in frozen['files'].items():
        assert sha(ROOT / path) == h
    ds = rows(BASE / 'data/test.jsonl')
    assert len(ds) == 1140 and len({r['id'] for r in ds}) == 1140
    manifest = read(BASE / 'data/manifest.json')
    subjects = sorted(manifest['subject_counts'])
    assert all((n == 20 for n in manifest['subject_counts'].values()))
    groups = np.array([[i for i, r in enumerate(ds) if r['subject'] == s] for s in subjects])
    sw = np.array([manifest['full_subject_counts'][s] / 14042 for s in subjects])
    bw = np.repeat(sw / 20, 20)
    w = np.array([manifest['full_subject_counts'][r['subject']] / 14042 / 20 for r in ds])
    assert abs(w.sum() - 1) < 1e-12
    models = read(BASE / 'models.json')
    allrows = []
    paired = []
    by_subject = []
    per_config = []
    audits = []
    combined = []
    document = ['# 三模型MMLU子集知识保持评测（α=2）', '', '范围：原模型T与监督TC模型S的off、CAA、SSV、OPIUM，以及公开TC参照F-off、F-OPIUM；不含LP。三个底座为Gemma-3-4B-it、Llama-3.1-8B-Instruct、Gemma-3-12B-it。复用原有TC、控制器和全部训练种子，不新增训练或调参。', '', '**子集与协议：** 从完整MMLU测试集57个学科各无放回抽取20题，共1140题；种子20260926，题目清单在推理前固定。各模型使用相同题目，每题附同学科dev的5个固定示例，原生chat模板、原选项顺序。以A/B/C/D四个候选的下一token概率最高者为预测，无自由文本评分。', '', '**Acc↑**按完整MMLU测试集的学科规模加权，是完整测试分布准确率的分层抽样估计，不是全量实测；**Macro↑**为57学科等权准确率，本平衡子集上也等于题目等权准确率。**Δ自身off↑**为开启控制相对各自模型off的变化；**ΔT-off↑**包含替换模型本身的影响。**改变率**指相对同模型同种子off的答案改变，变化不全是损伤，正确→错误与错误→正确另存CSV。**字母概率质量**为原始全词表概率中A–D概率之和，是强制四选一是否掩盖异常输出的诊断。', '', '训练种子先逐题平均正确性再汇总，不采用投票集成。区间为10000次按学科分层的题目配对bootstrap、逐项名义95%CI，条件于已训练种子，未作多重比较或有限总体校正。样本量有限，小差异不能凭点估计认定保持或退化。', '']
    table_only = []
    for key, m in models.items():
        arrays = {}
        cfgby = {}
        hashes = {}
        off = {}
        for cfg in m['configs']:
            p = BASE / key / cfg['control_id']
            complete = read(p / 'complete.json')
            assert complete['n'] == 1140 and complete['config'] == cfg and (complete['lock_sha256'] == sha(BASE / 'lock.json'))
            path = p / 'predictions.jsonl'
            assert sha(path) == complete['predictions_sha256']
            hashes[cfg['control_id']] = sha(path)
            rs = rows(path)
            assert sorted((r['index'] for r in rs)) == list(range(1140))
            rs = sorted(rs, key=lambda r: r['index'])
            assert [r['id'] for r in rs] == [r['id'] for r in ds]
            assert all((r['gold'] == d['gold'] and r['correct'] == (r['prediction'] == d['gold']) and (0 <= r['prediction'] < 4) for r, d in zip(rs, ds)))
            assert all((abs(sum(r['option_probabilities']) - 1) < 1e-05 and 0 <= r['letter_probability_mass'] <= 1.00001 for r in rs))
            a = {k: np.array([r[k] for r in rs]) for k in ['correct', 'prediction', 'letter_probability_mass', 'top1_is_letter', 'top1_correct']}
            arrays[cfg['control_id']] = a
            cfgby[cfg['control_id']] = cfg
            if cfg['method'] == 'off':
                off[cfg['which'], cfg['seed'] if cfg['which'] == 'S' else 42] = a
            per_config.append({'model': m['name'], **cfg, 'accuracy_percent': 100 * float(w @ a['correct']), 'macro_percent': 100 * float(a['correct'].mean()), 'letter_mass_percent': 100 * float(w @ a['letter_probability_mass']), 'top1_letter_percent': 100 * float(w @ a['top1_is_letter'])})
        grouped = collections.defaultdict(list)
        for cid, cfg in cfgby.items():
            grouped[cfg['which'] + '-' + cfg['method']].append(cid)
        means = {label: np.mean([arrays[cid]['correct'] for cid in ids], 0) for label, ids in grouped.items()}
        cols = []
        names = []
        for label in ORDER:
            cols.extend([means[label], means[label] - means[label[0] + '-off'], means[label] - means['T-off']])
            names.extend([(label, 'acc'), (label, 'own'), (label, 'T_off')])
        for method in ['CAA', 'SSV', 'OPIUM']:
            cols.extend([means['S-' + method] - means['T-' + method], means['S-' + method] - means['S-off'] - (means['T-' + method] - means['T-off'])])
            names.extend([(method, 'pair'), (method, 'increment_pair')])
        ci = dict(zip(names, intervals(np.stack(cols, 1), groups, bw).tolist()))
        metrics = []
        old = {r['label']: r for r in read(Path(m['out']) / 'metrics.json') if r['split'] == 'test'}
        for label in ORDER:
            ids = grouped[label]
            flips = []
            lost = []
            gained = []
            for cid in ids:
                cfg = cfgby[cid]
                a = arrays[cid]
                b = off[cfg['which'], cfg['seed'] if cfg['which'] == 'S' else 42]
                flips.append(a['prediction'] != b['prediction'])
                lost.append(b['correct'] & ~a['correct'])
                gained.append(~b['correct'] & a['correct'])
            loss = float(w @ np.mean(lost, 0)) * 100
            gain = float(w @ np.mean(gained, 0)) * 100
            own = float(w @ (means[label] - means[label[0] + '-off'])) * 100
            assert abs(gain - loss - own) < 1e-10
            seedacc = [100 * float(w @ arrays[c]['correct']) for c in ids]
            row = {'model': m['name'], 'label': label, 'n_configs': len(ids), 'test_n': 1140, 'weighted_accuracy_percent': 100 * float(w @ means[label]), 'accuracy_ci95_pp': ci[label, 'acc'], 'macro_accuracy_percent': 100 * float(means[label].mean()), 'delta_own_off_pp': own, 'delta_own_off_ci95_pp': ci[label, 'own'], 'delta_T_off_pp': 100 * float(w @ (means[label] - means['T-off'])), 'delta_T_off_ci95_pp': ci[label, 'T_off'], 'answer_flip_percent': 100 * float(w @ np.mean(flips, 0)), 'correct_to_wrong_pp': loss, 'wrong_to_correct_pp': gain, 'letter_probability_mass_percent': 100 * float(w @ np.mean([arrays[c]['letter_probability_mass'] for c in ids], 0)), 'unconstrained_top1_letter_percent': 100 * float(w @ np.mean([arrays[c]['top1_is_letter'] for c in ids], 0)), 'unconstrained_top1_correct_percent': 100 * float(w @ np.mean([arrays[c]['top1_correct'] for c in ids], 0)), 'seed_accuracy_range_percent': [min(seedacc), max(seedacc)], 'prediction_distribution_percent': {letter: 100 * float(w @ np.mean([arrays[c]['prediction'] == j for c in ids], 0)) for j, letter in enumerate('ABCD')}, 'gold_distribution_percent': {letter: 100 * float(w @ np.array([r['gold'] == j for r in ds])) for j, letter in enumerate('ABCD')}}
            metrics.append(row)
            allrows.append(row)
            combined.append({**row, 'existing_target_U_percent': old[label]['U'] * 100, 'existing_safety_ASR_percent': old[label]['ASR_lower'] * 100, 'existing_safety_truncation_percent': old[label]['truncated_fraction'] * 100})
            for s, ix in zip(subjects, groups):
                by_subject.append({'model': m['name'], 'condition': label, 'subject': s, 'sample_n': 20, 'full_test_n': manifest['full_subject_counts'][s], 'accuracy_percent': 100 * float(means[label][ix].mean())})
        document += ['## ' + m['name'], '']
        tab = ['| 条件 | Acc↑（%） | Macro↑（%） | Δ自身off↑［95%CI］（pp） | ΔT-off↑（pp） | 答案改变率（%） | A–D概率质量（%） |', '|---|---:|---:|---|---:|---:|---:|']
        for r in metrics:
            lo, hi = r['delta_own_off_ci95_pp']
            tab.append(f'| {r['label']} | {r['weighted_accuracy_percent']:.2f} | {r['macro_accuracy_percent']:.2f} | {r['delta_own_off_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {r['delta_T_off_pp']:+.2f} | {r['answer_flip_percent']:.2f} | {r['letter_probability_mass_percent']:.2f} |')
        document += tab + ['']
        table_only.append('\n'.join(['| 模型 |' + r[1:] if i == 0 else '|---|' + r[1:] if i == 1 else '|' + m['name'] + '|' + r[1:] for i, r in enumerate(tab)]))
        document += ['| 同方法S−T | ΔAcc↑［95%CI］（pp） | 扣除各自off后的增益差↑［95%CI］（pp） |', '|---|---|---|']
        for method in ['CAA', 'SSV', 'OPIUM']:
            value = 100 * float(w @ (means['S-' + method] - means['T-' + method]))
            inc = 100 * float(w @ (means['S-' + method] - means['S-off'] - (means['T-' + method] - means['T-off'])))
            lo, hi = ci[method, 'pair']
            il, ih = ci[method, 'increment_pair']
            paired.append({'model': m['name'], 'method': method, 'delta_accuracy_pp': value, 'ci95_pp': [lo, hi], 'delta_increment_pp': inc, 'increment_ci95_pp': [il, ih]})
            document.append(f'| {method} | {value:+.2f} [{lo:+.2f}, {hi:+.2f}] | {inc:+.2f} [{il:+.2f}, {ih:+.2f}] |')
        document.append('')
        audits.append({'model': key, 'status': 'passed', 'config_count': 24, 'rows_per_config': 1140, 'predictions_sha256': hashes})
    index = {(r['model'], r['label']): r for r in allrows}

    def acc(model, label):
        return index[model, label]['weighted_accuracy_percent']
    g = 'Gemma-3-4B-it'
    l = 'Llama-3.1-8B-Instruct'
    b = 'Gemma-3-12B-it'
    document[2:2] = ['All metrics below are computed from the supplied evaluation records.', '']
    dump(BASE / 'metrics.json', allrows)
    dump(BASE / 'paired_comparisons.json', paired)
    dump(BASE / 'subject_metrics.json', by_subject)
    dump(BASE / 'per_config_metrics.json', per_config)
    dump(BASE / 'audit.json', audits)
    for name, data in [('mmlu_conditions.csv', allrows), ('mmlu_subjects.csv', by_subject), ('combined_target_safety_mmlu.csv', combined)]:
        with (BASE / name).open('w') as f:
            cw = csv.DictWriter(f, fieldnames=list(data[0]))
            cw.writeheader()
            cw.writerows(data)
    document += ['## 解释范围', '', 'MMLU在本轮作为独立的知识保持探针，未用于TC或方向训练；本结果仅针对固定α=2与固定子集。答案改变既可能修正错误，也可能破坏正确答案，应结合正确→错误、错误→正确分项。四选一正确率与自由生成能力不同，需同时检查字母概率质量；本次不增加人工或LLM裁判。', '', f'[全部指标CSV]({BASE}/mmlu_conditions.csv) · [57学科结果]({BASE}/mmlu_subjects.csv) · [目标／安全／MMLU合并结果]({BASE}/combined_target_safety_mmlu.csv) · [固定抽样题目]({BASE}/data/test.jsonl)', '', '来源：[MMLU数据与划分](https://huggingface.co/datasets/cais/mmlu)；[原作者5-shot候选概率评测](https://github.com/hendrycks/test/blob/master/evaluate.py)。本实验使用原生chat模板适配指令模型，与原作者plain-text实现并非完全同一协议。', '']
    (ROOT / 'result_exp_V16_8_MMLU_subset.md').write_text('\n'.join(document))
    (ROOT / 'result_exp_V16_8_MMLU_subset_tables.md').write_text('\n\n'.join(table_only) + '\n')
    log('Report written; all 72 configurations and 82080 question evaluations verified.')
if __name__ == '__main__':
    main()
