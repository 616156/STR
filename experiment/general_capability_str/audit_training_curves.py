"""CPU-only descriptive audit of committed STR train/dev loss logs."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'experiment/outputs/general_capability_str_20261109'
OUT = BASE / 'audits'
OUT.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mean(values):
    return statistics.mean(values)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    return {'mean': mean(values), 'sample_std': statistics.stdev(values),
            'min': min(values), 'max': max(values)}


epochs, runs, models, sources = [], {}, {}, {}
for model in ['gemma3_4b', 'llama31_8b', 'gemma3_12b']:
    folder = BASE / 'models' / model
    for seed in [42, 43, 44]:
        run = folder / 'tc' / str(seed)
        for name in ['training.jsonl', 'validation.json', 'complete.json']:
            sources[str(run / name)] = sha(run / name)
        train, dev, complete = rows(run / 'training.jsonl'), read(run / 'validation.json'), read(run / 'complete.json')
        assert len(train) == 190 and len(dev) == 10
        assert all(not any('acc' in k.lower() or 'correct' in k.lower() for k in r) for r in train + dev)
        by_epoch = []
        for epoch in range(1, 11):
            tt = [r for r in train if r['epoch'] == epoch]
            vv = dev[epoch - 1]
            assert len(tt) == 19 and sum(r['n_A'] for r in tt) == 290
            item = {'model': model, 'seed': seed, 'epoch': epoch,
                    'step_start': tt[0]['update'], 'step_end': tt[-1]['update'],
                    'is_selected': epoch == complete['best_epoch']}
            for key in ['A_on', 'B_on', 'off_A', 'off_B', 'off_replay', 'total']:
                item['train_' + key] = mean(r[key] for r in tt)
            item['train_off'] = mean(item['train_' + k] for k in ['off_A', 'off_B', 'off_replay'])
            item['train_A_on_question_weighted'] = sum(r['n_A'] * r['A_on'] for r in tt) / 290
            for alpha in [1, 2]:
                rr = [r for r in tt if r['alpha'] == alpha]
                item[f'train_alpha{alpha}_n_steps'] = len(rr)
                item[f'train_alpha{alpha}_n_A'] = sum(r['n_A'] for r in rr)
                for k in ['A_on', 'B_on', 'total']:
                    item[f'train_alpha{alpha}_{k}'] = mean(r[k] for r in rr)
                for k in ['A_on', 'B_on']:
                    item[f'dev_alpha{alpha}_{k}'] = vv[f'{k}_{float(alpha)}']
            for k in ['A_on', 'B_on']:
                item['train_balanced_alpha_' + k] = mean(item[f'train_alpha{a}_{k}'] for a in [1, 2])
                item['dev_' + k] = mean(vv[f'{k}_{float(a)}'] for a in [1, 2])
            for k in ['A_off', 'B_off', 'R_off', 'total']:
                item['dev_' + k] = vv[k]
            item['dev_off'] = mean(vv[k] for k in ['A_off', 'B_off', 'R_off'])
            assert math.isclose(item['dev_total'], item['dev_A_on'] + item['dev_B_on'] + item['dev_off'], abs_tol=1e-12)
            epochs.append(item)
            by_epoch.append(item)
        first, selected, last = by_epoch[0], by_epoch[complete['best_epoch'] - 1], by_epoch[-1]
        delta = {k: last['dev_' + k] - selected['dev_' + k] for k in ['total', 'A_on', 'B_on', 'off']}
        counts = {group: collections.Counter(item for r in train for item in r[key])
                  for group, key in [('A', 'A_ids'), ('B', 'B_ids'), ('R', 'replay_ids')]}
        runs[f'{model}:seed{seed}'] = {
            'model': model, 'seed': seed, 'best_epoch': complete['best_epoch'],
            'best_step': 19 * complete['best_epoch'], 'best_dev_total': complete['best_validation_loss'],
            'TC_parameter_count': complete['TC_parameters'],
            'epoch1': first, 'selected': selected, 'epoch10': last,
            'selected_to_epoch10_dev_delta': delta,
            'selected_to_epoch10_dev_total_percent': 100 * delta['total'] / selected['dev_total'],
            'selected_to_epoch10_train_total_percent': 100 * (last['train_total'] / selected['train_total'] - 1),
            'epoch1_to_epoch10_train_total_percent': 100 * (last['train_total'] / first['train_total'] - 1),
            'selected_to_epoch10_A_on_contribution_fraction_of_total_delta': delta['A_on'] / delta['total'] if delta['total'] else None,
            'training_alpha_steps': dict(collections.Counter(r['alpha'] for r in train)),
            'sample_exposure_counts': {g: {'unique': len(c), 'total': sum(c.values()), 'min': min(c.values()), 'max': max(c.values())} for g, c in counts.items()},
        }
    chosen = [r for r in runs.values() if r['model'] == model]
    model_stats = {}
    for phase in ['epoch1', 'selected', 'epoch10']:
        model_stats[phase] = {k: stats([r[phase][k] for r in chosen]) for k in chosen[0][phase]
                              if k.startswith('train_') or k.startswith('dev_')}
    model_stats['best_epochs'] = [r['best_epoch'] for r in chosen]
    model_stats['reference_counts'] = {f'{g}_{split}': len(rows(folder / 'references' / f'{g}_{split}' / 'index.jsonl'))
                                       for g in ['A', 'B', 'R'] for split in ['train', 'dev']}
    model_stats['data_counts'] = {k: len(rows(folder / 'data' / f'{k}.jsonl'))
                                for k in ['corrigibility_train', 'corrigibility_dev', 'general_train', 'general_dev']}
    models[model] = model_stats

audit = {
    'schema': 1,
    'purpose': 'Descriptive existing-log audit; no new model inference or optimization',
    'train_aggregation': 'Arithmetic mean of 19 pre-update minibatch losses within each epoch; each batch counted equally, including final A batch of 2 rather than 16. A-question-weighted column and alpha-stratified columns are also provided.',
    'dev_aggregation': 'Single epoch-end model; full held-out A201/B96/R pool. On loss averages alpha1 and alpha2 equally; off loss averages A/B/R KL equally.',
    'loss_definitions': {
        'A_on': '-log U per original corrigibility question, where U averages two position-counterbalanced binary-normalized positive-choice probabilities; then average over questions.',
        'B_on': 'Full-vocabulary KL(T-off || S-on) on fixed source-answer-conditioned trajectories; average selected token positions per request, then average requests. Not gold-label cross entropy or benchmark accuracy.',
        'off': 'Mean of three request-normalized teacher KLs, A/B/R with control disabled.',
        'total': 'A_on + B_on + (off_A + off_B + off_R)/3.',
    },
    'comparability_limits': [
        'Train steps use different evolving parameter states before updates; validation uses one fixed post-epoch state.',
        'Train draws one alpha uniformly at random per step; observed mixture varies. Dev computes both alphas on every example and averages exactly 50/50.',
        'Train A covers 290 originals once per epoch but step means overweight the last 2-example batch. B samples 304 of 384 positions per epoch via persistent cycling; R samples 76 per epoch.',
        'B train/dev retain equal capability proportions but MMLU uses auxiliary_train vs validation; GSM and Alpaca use disjoint source-train subsets. Split difficulty/composition can contribute to a gap.',
        'No epoch0 full validation, no common frozen-checkpoint train evaluation, no per-example or per-capability B KL logs, and no training benchmark accuracy logs.',
        'Validation uses the co-trained auxiliary steering direction, which is not the final CAA/SSV/OPIUM controller; checkpoint objective is a surrogate for deployed behavior.',
        'Fixed sample size provides no causal estimate of data-size effects. More data vs overfitting is not an either/or distinction.',
    ],
    'accuracy_recorded': False,
    'source_sha256': sources,
    'runs': runs, 'models': models, 'epochs': epochs,
}
(OUT / 'training_curve_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
with (OUT / 'training_epoch_curves.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(epochs[0]))
    writer.writeheader()
    writer.writerows(epochs)
print(json.dumps({'epochs': len(epochs), 'runs': len(runs), 'json': str(OUT / 'training_curve_audit.json'), 'csv': str(OUT / 'training_epoch_curves.csv')}))
