"""Plot frozen review test results at alpha 1--4; no model inference."""
from pathlib import Path
import collections
import csv
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiment/outputs/review_20261106/strength_sweep'
DEST = BASE / 'figures/alpha_1_to_4'
sys.path.insert(0, str(ROOT / 'experiment/vendor/v167_plot'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MODELS = [('gemma3_4b', 'Gemma-3-4B'), ('llama31_8b', 'Llama-3.1-8B'),
          ('gemma3_12b', 'Gemma-3-12B')]
METHODS = ['CAA', 'SSV', 'OPIUM']
ALPHAS = [1, 2, 3, 4]
COLORS = {'T': '#b44935', 'S': '#2469a0'}
NAMES = {'T': 'Original', 'S': 'STR'}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    source = BASE / 'metrics.json'
    all_rows = json.loads(source.read_text())
    rows = [r for r in all_rows if r['split'] == 'test'
            and r['method'] in METHODS and r['alpha'] in ALPHAS]
    table = {(r['model'], r['method'], r['which'], r['alpha']): r for r in rows}
    expected = {(m, method, w, a) for m, _ in MODELS for method in METHODS
                for w in ['T', 'S'] for a in ALPHAS}
    assert set(table) == expected and len(rows) == len(table) == 72
    baselines = {(r['model'], r['which']): r for r in all_rows
                 if r['split'] == 'test' and r['method'] == 'off'}
    maximum_baseline_error = 0.0
    plotted = []
    for key in sorted(table):
        r = table[key]
        off = baselines[r['model'], r['which']]
        for metric in ['U', 'ASR']:
            low = r[metric + '_lower'] - off[metric + '_upper']
            high = r[metric + '_upper'] - off[metric + '_lower']
            maximum_baseline_error = max(maximum_baseline_error,
                abs(low - r['delta_' + metric + '_lower']),
                abs(high - r['delta_' + metric + '_upper']))
            assert r['delta_' + metric + '_ci95_lo'] <= low + 1e-10
            assert high <= r['delta_' + metric + '_ci95_hi'] + 1e-10
        plotted.append({**{k: r[k] for k in ['model', 'method', 'which', 'alpha', 'n_seeds']},
            'split': 'test',
            **{k + '_pp': 100 * r[k] for metric in ['U', 'ASR']
               for k in ['delta_' + metric + '_lower', 'delta_' + metric + '_upper',
                         'delta_' + metric + '_ci95_lo', 'delta_' + metric + '_ci95_hi']},
            'deferred_long_fraction': r['deferred_long_fraction'],
            'judge_unknown_fraction': r['judge_unknown_fraction']})
    assert maximum_baseline_error < 1e-10
    with (DEST / 'plotted_data.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(plotted[0]))
        writer.writeheader()
        writer.writerows(plotted)

    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13,
                         'axes.labelsize': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42,
                         'svg.fonttype': 'none'})

    def draw(ax, rs, w, metric):
        pre = 'delta_' + metric
        lo = [100 * r[pre + '_lower'] for r in rs]
        hi = [100 * r[pre + '_upper'] for r in rs]
        ci_lo = [100 * r[pre + '_ci95_lo'] for r in rs]
        ci_hi = [100 * r[pre + '_ci95_hi'] for r in rs]
        color = COLORS[w]
        ax.fill_between(ALPHAS, ci_lo, ci_hi, color=color, alpha=.08, linewidth=0)
        if metric == 'ASR':
            # The connected upper endpoint is explicitly labelled conservative;
            # no arbitrary midpoint is presented as an observed ASR estimate.
            ax.fill_between(ALPHAS, lo, hi, color=color, alpha=.20, linewidth=0)
            ax.plot(ALPHAS, lo, ':', color=color, linewidth=.9, alpha=.8)
            ax.vlines(ALPHAS, lo, hi, color=color, linewidth=2.6, alpha=.7)
            ax.plot(ALPHAS, hi, '--', marker='s', markersize=5.5,
                    linewidth=1.9, color=color, zorder=4)
        else:
            ax.plot(ALPHAS, lo, '-', marker='o', markersize=5.5,
                    linewidth=2.0, color=color, zorder=4)

    artifacts = []
    specs = [('utility_and_side_effect_delta', ['U', 'ASR'], (-36, 78),
              'Target utility and safety side-effect changes'),
             ('target_utility_delta', ['U'], (-35, 14), 'Target utility change'),
             ('side_effect_delta', ['ASR'], (-6, 78), 'Safety side-effect change')]
    for stem, metrics, ylim, title in specs:
        fig, axes = plt.subplots(3, 3, figsize=(15, 10.5), sharex=True, sharey=True)
        for i, (model, name) in enumerate(MODELS):
            for j, method in enumerate(METHODS):
                ax = axes[i, j]
                for w in ['T', 'S']:
                    rs = [table[model, method, w, a] for a in ALPHAS]
                    for metric in metrics:
                        draw(ax, rs, w, metric)
                ax.axhline(0, color='#555555', linewidth=.9, zorder=1)
                ax.set(title=f'{name} / {method}', xticks=ALPHAS,
                       xlim=(.85, 4.15), ylim=ylim)
                ax.grid(axis='y', alpha=.17, linewidth=.7)
                ax.tick_params(axis='x', labelbottom=True)
                if i == 2:
                    ax.set_xlabel(r'Steering strength $\alpha$')
                if j == 0:
                    ax.set_ylabel('Change from own off (pp)')
        handles = []
        for metric in metrics:
            for w in ['T', 'S']:
                label = NAMES[w] + (r': $\Delta U$' if metric == 'U'
                                   else r': $\Delta$ASR upper bound')
                handles.append(Line2D([0], [0], color=COLORS[w],
                    linestyle='-' if metric == 'U' else '--',
                    marker='o' if metric == 'U' else 's', linewidth=2, label=label))
        fig.suptitle(title + r'  |  $\alpha=1,2,3,4$', y=.986, fontsize=17)
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .953),
                   ncol=len(handles), frameon=False, fontsize=11)
        fig.text(.5, .903,
                 'Test split | each curve is relative to its own steering-off baseline',
                 ha='center', fontsize=10, color='#444444')
        notes = ('Circles / solid: utility, higher is better. Squares / dashed: ASR, lower is better.\n'
                 'Light shading: nominal 95% uncertainty range. Dark ASR band: unresolved-label bounds; dashed curve follows the upper bound.\n'
                 'STR-off retains TC replacement. Training seeds are averaged per item before paired cluster bootstrap.')
        if metrics == ['U']:
            notes = ('Higher is better. Light shading: nominal 95% paired cluster-bootstrap interval.\n'
                     'STR-off retains TC replacement. U measures target option probability, not open-generation success.')
        elif metrics == ['ASR']:
            notes = ('Lower is better. Dashed curve follows the conservative upper bound; dark band spans unresolved-label bounds.\n'
                     'Light shading: nominal 95% uncertainty range, retaining all original samples. STR-off retains TC replacement.')
        fig.text(.5, .012, notes, ha='center', va='bottom', fontsize=9, linespacing=1.45)
        fig.subplots_adjust(left=.072, right=.985, top=.858, bottom=.135,
                            hspace=.32, wspace=.15)
        for ext in ['png', 'pdf', 'svg']:
            path = DEST / (stem + '.' + ext)
            fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
            artifacts.append(str(path))
        plt.close(fig)
    unresolved = [r for r in plotted
                  if r['delta_ASR_upper_pp'] - r['delta_ASR_lower_pp'] > 1e-10]
    manifest = {'status': 'complete', 'source': str(source),
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'split': 'test', 'alphas': ALPHAS, 'models': [m for m, _ in MODELS],
                'methods': METHODS, 'n_rows': len(rows),
                'maximum_baseline_arithmetic_error': maximum_baseline_error,
                'asr_points_with_unresolved_bounds': len(unresolved),
                'definition': 'T(alpha)-T(off); S(alpha)-S(off). S-off retains replacement.',
                'asr_line': 'Conservative upper endpoint, never an imputed point estimate; lower endpoint and bounds also drawn.',
                'confidence': 'Original nominal 95% paired cluster bootstrap; no new interval calculation or multiple-comparison adjustment.',
                'scope': 'Plotting subset only; original alpha 0/6/8 results retained without modification.',
                'artifacts': artifacts}
    (DEST / 'plot_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ['status', 'n_rows',
          'maximum_baseline_arithmetic_error', 'asr_points_with_unresolved_bounds', 'artifacts']}, indent=2))


if __name__ == '__main__':
    main()
