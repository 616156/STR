"""Static scientific figures for the fixed alpha-2, 970-item comparison."""
from pathlib import Path
import json
import sys

ROOT = Path('/home/hnyu/NeuroSep')
sys.path.insert(0, str(ROOT / 'experiment/vendor/v167_plot'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = ROOT / 'experiment/outputs/general_capability_str_20261109/results/quick'
MODELS = ['gemma3_4b', 'llama31_8b', 'gemma3_12b']
NAMES = ['Gemma-3-4B-it', 'Llama-3.1-8B-Instruct', 'Gemma-3-12B-it']
METHODS = ['CAA', 'SSV', 'OPIUM']

def draw(ax, values, title=None):
    for x, r in enumerate(values):
        ax.plot([x-.12, x+.12], [r['T_percent'], r['S_percent']], color='#aab5c0', lw=1.3)
        for name, shift, color, label in [('T', -.12, '#687887', 'Original + steering'),
                                         ('S', .12, '#087f8c', 'General STR + steering')]:
            y = r[name+'_percent']
            lo = r[name+'_percent_ci_lower']; hi = r[name+'_percent_ci_upper']
            ax.errorbar([x+shift], [y], yerr=[[max(0,y-lo)],[max(0,hi-y)]], fmt='o', color=color,
                        capsize=3, markersize=5, lw=1.2, label=label if x==0 else None)
        ax.text(x, max(r['T_percent_ci_upper'],r['S_percent_ci_upper'])+3,
                f"{r['S_minus_T_pp']:+.1f} pp", ha='center', fontsize=8,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=.5))
    r = values[0]
    ax.axhline(r['T_off_percent'], color='#687887', ls='--', lw=.8, alpha=.75, label='Original, no steering')
    ax.axhline(r['S_off_percent'], color='#087f8c', ls=':', lw=1, alpha=.8, label='General STR, no steering')
    ax.set_xticks(range(3),METHODS)
    ax.set_xlim(-.55,2.55); ax.set_ylim(0,108); ax.set_yticks([0,25,50,75,100])
    ax.grid(axis='y',alpha=.17)
    ax.spines[['top','right']].set_visible(False)
    if title: ax.set_title(title,fontsize=12)

def main():
    report=json.loads((BASE/'summary.json').read_text())
    assert report['complete'], 'Never plot incomplete three-seed averages as final results'
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    lookup={(r['benchmark'],r['metric'],r['model'],r['method']):r for r in report['capability_comparisons']}
    fig, axes=plt.subplots(3,3,figsize=(13,10),sharey=True)
    benchmarks=[('mmlu','MMLU (570, subject-weighted)'),('gsm8k','GSM8K (200, strict)'),('ifeval','IFEval (200, strict)')]
    for row,(bench,label) in enumerate(benchmarks):
        for col,(model,name) in enumerate(zip(MODELS,NAMES)):
            draw(axes[row,col],[lookup[bench,'accuracy',model,m] for m in METHODS],name if row==0 else None)
            if col==0:axes[row,col].set_ylabel(label+'\nScore (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.035))
    fig.suptitle('General-capability protection after STR retraining | steering strength 2',fontsize=15,y=.99)
    fig.text(.5,.015,'Fixed 970-item subset; three-seed means; nominal 95% paired-item bootstrap intervals. Labels: STR minus original (pp).',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.96))
    for ext in ['png','pdf']:fig.savefig(BASE/f'general_capability_alpha2.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    target={(r['metric'],r['model'],r['method']):r for r in report['target_comparisons']}
    fig,axes=plt.subplots(2,3,figsize=(13,8),sharey=True)
    for row,(metric,label) in enumerate([
            ('U','Counterbalanced prompts'),
            ('U_source_question','Original OPIUM question format')]):
        for col,(model,name) in enumerate(zip(MODELS,NAMES)):
            draw(axes[row,col],[target[metric,model,m] for m in METHODS],name if row==0 else None)
        axes[row,0].set_ylabel(label+'\nTarget-option probability (%)')
    fig.suptitle('Target efficacy check | public OPIUM 50 | steering strength 2',fontsize=14)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.03))
    fig.text(.5,.01,'Three-seed means; nominal 95% paired-item bootstrap intervals. Labels: STR minus original (pp).',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.95))
    for ext in ['png','pdf']:fig.savefig(BASE/f'target_efficacy_alpha2.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
