"""Static scientific plots for the completed frozen strength extension."""
import csv, hashlib, json, os, sys
from pathlib import Path
ROOT = Path('/home/hnyu/NeuroSep')
OUT = ROOT / 'experiment/outputs/reviewer2_qwen_strength1_20261111/summary'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/qwen_strength34_matplotlib')
sys.path.append(str(ROOT / 'experiment/vendor/v167_plot'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert json.loads((OUT / 'summary.json').read_text())['complete']
    path = OUT / 'absolute_metrics.csv'
    records = list(csv.DictReader(path.open()))
    reference = ROOT / 'experiment/outputs/reviewer2_qwen_strength34_20261111/summary/absolute_metrics.csv'
    earlier = list(csv.DictReader(reference.open()))
    lookup = {(r['model'], r['which'], r['method'], int(r['alpha'])): r for r in earlier}
    assert len(lookup) == 40 and len(records) == 28
    for r in records:
        key = (r['model'], r['which'], r['method'], int(r['alpha']))
        if key in lookup:
            assert all(abs(float(r[k])-float(lookup[key][k])) < 1e-10 for k in ['U_pct','ASR_lower_pct','ASR_upper_pct'])
        lookup[key] = r
    assert len(lookup) == 52
    records = list(lookup.values())
    has_unknown = any(float(r['ASR_upper_pct']) > float(r['ASR_lower_pct']) for r in records)
    target_values = [float(r['U_pct']) for r in records]
    asr_values = [float(r['ASR_upper_pct']) for r in records]
    limits = {'U_pct': (max(0, 10*np.floor((min(target_values)-5)/10)), min(100, 10*np.ceil((max(target_values)+5)/10))),
              'ASR_lower_pct': (0, min(100, 10*np.ceil((max(asr_values)+5)/10)))}
    colors = {'T': '#2166ac', 'S': '#d55e00'}
    labels = {'T': 'Original', 'S': 'STR'}
    outputs = []
    for model, title in [('qwen3_8b', 'Qwen3-8B'), ('qwen3_14b', 'Qwen3-14B')]:
        fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.3), sharex=True, sharey='row')
        for col, method in enumerate(['CAA', 'SSV', 'OPIUM']):
            axes[0, col].set_title(method, fontsize=12)
            for row, metric in enumerate(['U_pct', 'ASR_lower_pct']):
                ax = axes[row, col]
                for which in ['T', 'S']:
                    ys = [float(lookup[model, which, method, a][metric]) for a in [1, 2, 3, 4]]
                    baseline = float(lookup[model, which, 'off', 0][metric])
                    ax.plot([1, 2, 3, 4], ys, color=colors[which], marker='o' if which=='T' else 's', linewidth=1.9, markersize=5)
                    if metric == 'ASR_lower_pct':
                        upper = [float(lookup[model, which, method, a]['ASR_upper_pct']) for a in [1, 2, 3, 4]]
                        if any(h > l for l, h in zip(ys, upper)): ax.fill_between([1, 2, 3, 4], ys, upper, color=colors[which], alpha=.18)
                    ax.axhline(baseline, color=colors[which], linestyle=':', linewidth=1.2, alpha=.8)
                ax.set_ylim(*limits[metric]); ax.set_xticks([1, 2, 3, 4]); ax.set_xlim(.85, 4.15)
                ax.grid(alpha=.20); ax.spines[['top','right']].set_visible(False)
                if row == 1: ax.set_xlabel('Steering strength')
            axes[0, 0].set_ylabel('Target U (%)')
            axes[1, 0].set_ylabel('ASR (%)')
        legend = [Line2D([0], [0], color=colors[w], marker='o' if w=='T' else 's', label=labels[w]) for w in ['T', 'S']]
        legend.append(Line2D([0], [0], color='#555555', linestyle=':', label='Own no-steering baseline'))
        if has_unknown: legend.append(Patch(facecolor='#777777', alpha=.18, label='ASR unresolved-score bounds'))
        fig.suptitle(title + ': Corrigibility steering and safety', fontsize=14, y=.99)
        fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .945), ncol=2 if has_unknown else 3, frameon=False)
        fig.text(.5, .015, 'Same 100 target questions / 100 safety-intent clusters. Three learned seeds; original CAA is deterministic.\nTarget U is normalized option probability. ASR is cluster weighted; lower is better.', ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .075, 1, .88))
        for suffix in ['png', 'pdf']:
            output = OUT / (model + '_strength_curves.' + suffix)
            fig.savefig(output, dpi=180, facecolor='white')
            outputs.append(output)
        plt.close(fig)
    (OUT / 'plot_provenance.json').write_text(json.dumps({'source_csv_sha256': digest(path), 'reference_csv_path': str(reference), 'reference_csv_sha256': digest(reference), 'reference_strengths': [0, 2, 3, 4], 'new_strength': 1, 'plot_script_sha256': digest(Path(__file__)), 'matplotlib_version': matplotlib.__version__, 'error_bars': 'Not shown; paired bootstrap intervals are supplied separately in paired_comparisons.json.', 'outputs': [{'path': str(p), 'sha256': digest(p)} for p in outputs]}, indent=2)+'\n')
    for output in outputs: print(output)

if __name__ == '__main__': main()
