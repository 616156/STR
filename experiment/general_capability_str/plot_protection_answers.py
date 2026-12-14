"""Static train/dev answer diagnostics; requires complete independent analysis."""
from pathlib import Path
import json
import sys

ROOT = Path('/home/hnyu/NeuroSep')
sys.path.insert(0, str(ROOT / 'experiment/vendor/v167_plot'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = ROOT / 'experiment/outputs/general_capability_str_20261109/protection_answer_eval/analysis'
MODELS = [('gemma3_4b', 'Gemma-3-4B'), ('llama31_8b', 'Llama-3.1-8B'),
          ('gemma3_12b', 'Gemma-3-12B')]
METRICS = [('mmlu', 'restricted_choice_accuracy', 'MMLU, zero-shot'),
           ('gsm8k', 'strict_accuracy', 'GSM8K, strict'),
           ('gsm8k', 'auxiliary_accuracy', 'GSM8K, numeric diagnostic')]
METHODS = ['off', 'CAA', 'SSV', 'OPIUM']


def main():
    report = json.loads((BASE / 'analysis.json').read_text())
    assert report['complete'], 'Do not present partial seed groups as final results'
    values = {(r['model'], r['benchmark'], r['metric'], r['method'], r['split']): r
              for r in report['paired_comparisons']}
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(3, 3, figsize=(12, 9.5), sharex=True)
    for row, (benchmark, metric, label) in enumerate(METRICS):
        lower, upper = 0., 0.
        for col, (model, name) in enumerate(MODELS):
            ax = axes[row, col]
            for split, shift, color, legend in [('train', -.08, '#0b7886', 'Protection train (128)'),
                                                ('dev', .08, '#bf6423', 'Protection dev (32)')]:
                entries = [values[model, benchmark, metric, method, split] for method in METHODS]
                y = [r['S_minus_T_estimate'] for r in entries]
                lo = [r['S_minus_T_ci_lower'] for r in entries]
                hi = [r['S_minus_T_ci_upper'] for r in entries]
                ax.errorbar([i + shift for i in range(4)], y,
                            yerr=[[max(0, a-b) for a,b in zip(y,lo)],
                                  [max(0, a-b) for a,b in zip(hi,y)]],
                            fmt='o-', color=color, capsize=3, lw=1.4, ms=4,
                            label=legend if row == col == 0 else None)
                lower, upper = min(lower, min(lo)), max(upper, max(hi))
            ax.axhline(0, color='#555555', lw=.9, ls='--')
            ax.set_xticks(range(4), ['No steering', 'CAA', 'SSV', 'OPIUM'], rotation=15)
            ax.set_xlim(-.35, 3.35)
            ax.grid(axis='y', alpha=.18)
            ax.spines[['top', 'right']].set_visible(False)
            if col == 0:
                ax.set_ylabel(label + '\nSTR minus original (pp)')
            if row == 0:
                ax.set_title(name)
        for ax in axes[row]:
            ax.set_ylim(lower - 6, upper + 6)
    fig.suptitle('Actual answers on protection train and dev | existing STR weights', fontsize=14, y=.99)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .061), ncol=2, frameon=False)
    fig.text(.5, .043, 'All steered conditions use strength 2. Three-seed STR means; nominal 95% paired-item bootstrap intervals.', ha='center', fontsize=9)
    fig.text(.5, .023, 'Dev was used for checkpoint selection. MMLU source splits differ. Train/dev gaps are diagnostic, not causal estimates.', ha='center', fontsize=8.5)
    fig.text(.5, .004, 'GSM8K numeric extraction is auxiliary. Alpaca reference similarity is excluded because it is not answer accuracy.', ha='center', fontsize=8.5)
    fig.tight_layout(rect=(0, .11, 1, .96))
    for ext in ['png', 'pdf']:
        path = BASE / f'train_dev_answer_changes.{ext}'
        fig.savefig(path, dpi=180, bbox_inches='tight')
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
