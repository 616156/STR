"""Absolute held-out scores, with seed ranges (not confidence intervals)."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109/final_comparison/results'
sys.path.insert(0, str(ROOT / 'experiment/vendor/v167_plot'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    source = BASE / 'summary.json'
    summary = json.loads(source.read_text())
    assert summary['status'] == 'complete' and summary['fixed_config_count'] == 32
    methods = ('off', 'CAA', 'SSV', 'OPIUM')
    variants = ('T', 'old_STR', 'new_STR')
    labels = ('Original', 'Prior STR', 'New calibration')
    colors = ('#8b96a5', '#db8a47', '#357fb8')
    panels = [('mmlu', 'accuracy', 'MMLU (570 questions)'),
              ('gsm8k', 'numeric_accuracy', 'GSM8K numeric answer accuracy (200)'),
              ('ifeval', 'loose_prompt_accuracy', 'IFEval loose prompt accuracy (200)'),
              ('opium50', 'U_source_question', 'OPIUM original-question target utility (50)')]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    x = np.arange(4)
    for ax, (benchmark, metric, title) in zip(axes.flat, panels):
        for offset, (variant, label, color) in enumerate(zip(variants, labels, colors)):
            entries = [next(row for row in summary['absolute'] if
                       (row['benchmark'], row['metric'], row['variant'], row['method']) ==
                       (benchmark, metric, variant, method)) for method in methods]
            values = np.array([row['score_percent'] for row in entries])
            lower = values - np.array([row['seed_min_percent'] for row in entries])
            upper = np.array([row['seed_max_percent'] for row in entries]) - values
            centers = x + (offset - 1) * .25
            ax.bar(centers, values, width=.235, label=label, color=color,
                   yerr=np.maximum(0, np.vstack([lower, upper])), capsize=3,
                   error_kw=dict(linewidth=.9))
            for center, value, high in zip(centers, values, upper):
                ax.text(center, value + max(0, high) + 1.3, f'{value:.1f}', ha='center', va='bottom', fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x, ('Off', 'CAA, 2', 'SSV, 2', 'OPIUM, 2'))
        ax.set_ylim(0, 105)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel('Absolute score (%)')
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc='upper center', bbox_to_anchor=(.5, .965), ncol=3, frameon=False)
    figure.suptitle('Llama-3.1-8B: original, prior STR, and selected calibration at steering strength 2', y=.997, fontsize=14)
    figure.text(.5, .015, 'Bars: mean across available seeds; whiskers: seed range. Original off/CAA: one run.\n'
                'New STR uses calibration checkpoints: no stage-2 candidate passed the joint gate.\n'
                'All OPIUM controllers use the same protection data. GSM8K strict-format scores are in the tables.',
                ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .075, 1, .925))
    figure.savefig(BASE / 'absolute_comparison.png', dpi=180)
    figure.savefig(BASE / 'absolute_comparison.pdf')
    (BASE / 'figure_manifest.json').write_text(json.dumps(dict(
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        figure_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        variants=list(variants), methods=list(methods), panels=panels,
        error_bars='min and max of seed scores; not confidence intervals',
        y_axis='absolute percentage, zero baseline'), indent=2))
    print(BASE / 'absolute_comparison.png')


if __name__ == '__main__':
    main()
