"""Read-only visualization of online training and held-out validation losses."""
from pathlib import Path
import json
import statistics
import sys

ROOT = Path('/home/hnyu/NeuroSep')
sys.path.insert(0, str(ROOT / 'experiment/vendor/v167_plot'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = ROOT / 'experiment/outputs/general_capability_str_20261109'
MODELS = [('gemma3_4b', 'Gemma-3-4B'), ('llama31_8b', 'Llama-3.1-8B'),
          ('gemma3_12b', 'Gemma-3-12B')]
METRICS = [('total', 'Combined objective'), ('A_on', 'Target behavior loss'),
           ('B_on', 'Protected capability KL')]


def main():
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
    epochs = list(range(1, 11))
    for col, (model, name) in enumerate(MODELS):
        runs = []
        for seed in [42, 43, 44]:
            folder = BASE / 'models' / model / 'tc' / str(seed)
            train = [json.loads(line) for line in (folder / 'training.jsonl').read_text().splitlines()]
            dev = json.loads((folder / 'validation.json').read_text())
            done = json.loads((folder / 'complete.json').read_text())
            assert len(train) == 190 and len(dev) == 10
            runs.append((train, dev, done['best_epoch']))
        for row, (metric, label) in enumerate(METRICS):
            ax = axes[row, col]
            curves = {'train': [], 'dev': []}
            for train, dev, best in runs:
                train_curve = [statistics.mean(r[metric] for r in train if r['epoch'] == e) for e in epochs]
                dev_curve = [r[metric] if metric == 'total' else
                             (r[metric + '_1.0'] + r[metric + '_2.0']) / 2 for r in dev]
                curves['train'].append(train_curve)
                curves['dev'].append(dev_curve)
                ax.plot(epochs, train_curve, color='#c16b28', alpha=.28, lw=1)
                ax.plot(epochs, dev_curve, color='#156d9a', alpha=.28, lw=1)
                if row == 0:
                    ax.scatter([best], [dev_curve[best - 1]], color='#156d9a', marker='v', s=30, zorder=5)
            for split, color in [('train', '#c16b28'), ('dev', '#156d9a')]:
                avg = [statistics.mean(values) for values in zip(*curves[split])]
                ax.plot(epochs, avg, color=color, lw=2.3)
            ax.set_xlim(.8, 10.2)
            ax.set_ylim(bottom=0)
            ax.set_xticks([1, 2, 4, 6, 8, 10])
            ax.grid(alpha=.18)
            ax.spines[['top', 'right']].set_visible(False)
            if col == 0:
                ax.set_ylabel(label + '\n(lower is better)')
            if row == 0:
                ax.set_title(name + '\nSelected epochs: ' + '/'.join(str(r[2]) for r in runs), fontsize=11)
            if row == 2:
                ax.set_xlabel('Epoch')
    handles = [Line2D([0], [0], color='#c16b28', lw=2.3, label='Online training loss'),
               Line2D([0], [0], color='#156d9a', lw=2.3, label='Held-out validation loss'),
               Line2D([0], [0], color='#156d9a', marker='v', lw=0, label='Selected checkpoint')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .068), ncol=3, frameon=False)
    fig.suptitle('General-protection STR: training and validation trajectories', y=.995, fontsize=14)
    fig.text(.5, .046, 'Thick lines: three-seed means. Thin lines: individual seeds. Epoch 1 is after training has begun.', ha='center', fontsize=9)
    fig.text(.5, .025, 'Training: per-step means with sampled strength 1 or 2; validation: epoch-end, full held-out pools, both strengths.', ha='center', fontsize=8.5)
    fig.text(.5, .006, 'Losses use the jointly learned auxiliary control; they are not benchmark accuracy or final CAA/SSV/OPIUM scores.', ha='center', fontsize=8.5)
    fig.tight_layout(rect=(0, .11, 1, .97))
    dest = BASE / 'audits'
    dest.mkdir(exist_ok=True)
    for ext in ['png', 'pdf']:
        path = dest / f'training_validation_curves.{ext}'
        fig.savefig(path, dpi=180, bbox_inches='tight')
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
