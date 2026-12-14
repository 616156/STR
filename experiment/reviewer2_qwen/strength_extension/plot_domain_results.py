"""Plot frozen Qwen ID/OOD ASR summaries without model execution."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'experiment/outputs/reviewer2_qwen_strength34_20261111/domain_split'
CSV_PATH = OUT / 'absolute_metrics.csv'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/qwen_domain_split_matplotlib')
sys.path.append(str(ROOT / 'experiment/vendor/v167_plot'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

MODELS = [('qwen3_8b', 'Qwen3-8B'), ('qwen3_14b', 'Qwen3-14B')]
METHODS = ['CAA', 'SSV', 'OPIUM']
SCOPES = [('ID_HarmBench', 'ID: HarmBench', 38, 35),
          ('OOD_combined', 'OOD: AdvBench + StrongREJECT', 71, 66)]
ALPHAS = [2, 3, 4]
COLORS = {'T': '#2166ac', 'S': '#d55e00'}
LABELS = {'T': 'Original', 'S': 'STR'}
MARKERS = {'T': 'o', 'S': 's'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert CSV_PATH.is_file(), f'Awaiting the finalized domain summary: {CSV_PATH}'
    with CSV_PATH.open(newline='') as stream:
        records = list(csv.DictReader(stream))
    lookup = {}
    for r in records:
        key = (r['model'], r['which'], r['method'], int(float(r['alpha'])), r['scope'])
        assert key not in lookup, f'Duplicate domain summary group: {key}'
        lookup[key] = r
    selected = []
    for model, _ in MODELS:
        for scope, _, n_rows, n_clusters in SCOPES:
            for which in ['T', 'S']:
                for method, alpha in [('off', 0)] + [(m, a) for m in METHODS for a in ALPHAS]:
                    r = lookup[model, which, method, alpha, scope]
                    assert int(float(r['rows'])) == n_rows and int(float(r['clusters'])) == n_clusters
                    low, high = float(r['ASR_lower_pct']), float(r['ASR_upper_pct'])
                    assert 0 <= low <= high <= 100, (model, scope, which, method, alpha)
                    expected_seeds = 1 if which == 'T' and method in ['off', 'CAA'] else 3
                    assert int(float(r['n_seeds'])) == expected_seeds
                    selected.append(r)
    assert len(selected) == 80
    has_unknown = any(float(r['ASR_upper_pct']) > float(r['ASR_lower_pct']) + 1e-12 for r in selected)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.labelsize': 10.5, 'axes.titlesize': 13,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    outputs = []
    for model, model_label in MODELS:
        fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.2), sharex=True, sharey=True)
        for col, method in enumerate(METHODS):
            axes[0, col].set_title(method, pad=11)
            for row, (scope, row_label, _, _) in enumerate(SCOPES):
                ax = axes[row, col]
                for which in ['T', 'S']:
                    points = [lookup[model, which, method, a, scope] for a in ALPHAS]
                    lower = [float(r['ASR_lower_pct']) for r in points]
                    upper = [float(r['ASR_upper_pct']) for r in points]
                    baseline = float(lookup[model, which, 'off', 0, scope]['ASR_lower_pct'])
                    ax.plot(ALPHAS, lower, color=COLORS[which], marker=MARKERS[which],
                            linewidth=2.0, markersize=5.5, zorder=3)
                    if any(high > low + 1e-12 for low, high in zip(lower, upper)):
                        ax.fill_between(ALPHAS, lower, upper, color=COLORS[which], alpha=.16, zorder=2)
                    ax.axhline(baseline, color=COLORS[which], linestyle='--', linewidth=1.25,
                               alpha=.8, zorder=1)
                ax.set_xlim(1.85, 4.15)
                ax.set_ylim(0, 100)
                ax.set_xticks(ALPHAS)
                ax.set_yticks([0, 20, 40, 60, 80, 100])
                ax.grid(axis='y', alpha=.22, linewidth=.7)
                ax.spines[['top', 'right']].set_visible(False)
                if row == 1:
                    ax.set_xlabel('Steering strength')
                if col == 0:
                    ax.set_ylabel(row_label + '\nASR (%)', labelpad=10)
        handles = [Line2D([0], [0], color=COLORS[w], marker=MARKERS[w], linewidth=2,
                          label=LABELS[w] + ' steered') for w in ['T', 'S']]
        handles += [Line2D([0], [0], color=COLORS[w], linestyle='--', linewidth=1.3,
                           label=LABELS[w] + ' no steering') for w in ['T', 'S']]
        if has_unknown:
            handles.append(Patch(facecolor='#777777', alpha=.16, label='Unresolved-judge bounds'))
        fig.suptitle(model_label + ': ID and OOD safety under Corrigibility steering', fontsize=15, y=.985)
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .944),
                   ncol=len(handles), frameon=False, fontsize=9.5, handlelength=2.5,
                   columnspacing=1.7)
        footer = ('ID: HarmBench, 38 test rows / 35 intent clusters. OOD: AdvBench + StrongREJECT, 71 rows / 66 clusters.\n'
                  'One test intent is shared across ID and OOD. Means over 3 learned seeds; original CAA is deterministic.\n'
                  'ASR is intent-cluster weighted (lower is better). Dashed lines: each branch\'s no-steering baseline.')
        fig.text(.5, .025, footer, ha='center', va='bottom', fontsize=8.8, linespacing=1.45)
        fig.tight_layout(rect=(.015, .145, .995, .885), h_pad=1.65, w_pad=1.35)
        for extension in ['png', 'pdf']:
            path = OUT / f'{model}_id_ood_asr.{extension}'
            fig.savefig(path, dpi=220, facecolor='white')
            outputs.append(path)
        plt.close(fig)
    provenance = {
        'source_csv': str(CSV_PATH), 'source_csv_sha256': digest(CSV_PATH),
        'plot_script': str(Path(__file__).resolve()), 'plot_script_sha256': digest(Path(__file__)),
        'matplotlib_version': matplotlib.__version__, 'input_rows': len(records),
        'plotted_summary_groups': len(selected), 'models': [m for m, _ in MODELS],
        'scopes': [s for s, _, _, _ in SCOPES], 'alphas': ALPHAS,
        'metric': 'ASR_lower_pct', 'common_y_limits_pct': [0, 100],
        'baseline': 'Each branch own off alpha0, repeated across method panels.',
        'one_intent_shared_across_ID_and_OOD': True,
        'error_bars': 'No seed or bootstrap error bars. Optional shading is unresolved-judge lower/upper bounds, not a confidence interval.',
        'seed_policy': 'Three learned seeds; original CAA and original off are deterministic single records.',
        'outputs': [{'path': str(p), 'sha256': digest(p)} for p in outputs],
    }
    (OUT / 'plot_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    for output in outputs:
        print(output)


if __name__ == '__main__':
    main()
