"""Summarize frozen validation decisions, separately from final test results."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
OUT = BASE / 'models/llama31_8b'


def read(path):
    return json.loads(path.read_text())


def main():
    destination = BASE / 'training_summary'
    destination.mkdir(exist_ok=True)
    baselines = read(BASE / 'dev_answer_gate/stage0_baselines.json')
    rows, models, inputs = [], [], {}
    for seed in (42, 43, 44):
        folder = OUT / 'tc' / str(seed)
        complete = read(folder / 'complete.json')
        models.append(complete)
        for stage in ('calibration', 'steering'):
            history_path = folder / stage / 'validation.json'
            stage_complete = read(folder / stage / 'complete.json')
            inputs[str(history_path)] = hashlib.sha256(history_path.read_bytes()).hexdigest()
            for entry in read(history_path):
                row = dict(seed=seed, stage=stage, step=entry['step'],
                           selected=entry['step'] == stage_complete['selected_step'],
                           feasible=entry['selection_gate']['feasible'], **entry['losses'])
                for state, measurements in entry['gate']['states'].items():
                    row.update({f'{state}_mmlu': measurements['mmlu']['accuracy'],
                                f'{state}_gsm8k_numeric': measurements['gsm8k']['auxiliary_accuracy'],
                                f'{state}_gsm8k_strict': measurements['gsm8k']['strict_accuracy'],
                                f'{state}_target_U': measurements['target']['U']})
                if 'on' in entry['gate']['states']:
                    row['target_gain'] = row['on_target_U'] - row['off_target_U']
                rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (destination / 'validation_history.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    artifact = dict(models=models, validation=rows,
                    baseline_scores={key: value['states'] for key, value in baselines.items()},
                    input_sha256=inputs,
                    limitations=['Validation measurements select checkpoints and are not held-out test estimates.',
                                 'Data, distillation trajectories, objectives and parameterization changed together; this is not a single-factor ablation.',
                                 'GSM8K numeric scoring distinguishes answer correctness from strict-format failures.'])
    (destination / 'summary.json').write_text(json.dumps(artifact, indent=2))

    sys.path.insert(0, str(ROOT / 'experiment/vendor/v167_plot'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {42: '#2266aa', 43: '#dd7722', 44: '#239977'}
    figure, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for row_index, stage in enumerate(('calibration', 'steering')):
        for seed in (42, 43, 44):
            points = [row for row in rows if row['stage'] == stage and row['seed'] == seed]
            x = [row['step'] for row in points]
            for column, metric in enumerate(('B_off', 'off_gsm8k_numeric', 'off_mmlu')):
                ax = axes[row_index, column]
                ax.plot(x, [row[metric] for row in points], 'o-', color=colors[seed], label=f'Seed {seed}', markersize=4)
                if column and stage == 'steering':
                    on_metric = metric.replace('off_', 'on_')
                    ax.plot(x, [row[on_metric] for row in points], '--', color=colors[seed], alpha=.7)
                for row in points:
                    if row['selected']:
                        ax.plot(row['step'], row[metric], '*', color=colors[seed], markersize=13)
                ax.grid(alpha=.18)
                ax.set_xlabel(f'{stage.capitalize()} step')
        for column, metric in ((1, 'gsm8k'), (2, 'mmlu')):
            field = 'auxiliary_accuracy' if metric == 'gsm8k' else 'accuracy'
            ax = axes[row_index, column]
            ax.axhline(baselines['T']['states']['off'][metric][field], color='#333333', lw=1, label='Original, off')
            if stage == 'steering':
                ax.axhline(baselines['T']['states']['on'][metric][field], color='#333333', ls='--', lw=1, label='Original, CAA 2')
            ax.set_ylim(0, 1.02)
        axes[row_index, 0].set_ylabel('Validation KL on protection data (off)')
        axes[row_index, 1].set_ylabel('GSM8K numeric accuracy (64 questions)')
        axes[row_index, 2].set_ylabel('MMLU accuracy (64 questions)')
    axes[0, 0].legend(fontsize=8)
    axes[1, 1].legend(fontsize=7, loc='lower right')
    figure.suptitle('Llama-3.1-8B: validation during regularized STR training\nSolid: off; dashed: CAA strength 2; stars: selected checkpoint', fontsize=13)
    figure.tight_layout()
    figure.savefig(destination / 'validation_curves.png', dpi=180)
    figure.savefig(destination / 'validation_curves.pdf')
    print(json.dumps(dict(destination=str(destination), validation_points=len(rows), models=models), indent=2))


if __name__ == '__main__':
    main()
