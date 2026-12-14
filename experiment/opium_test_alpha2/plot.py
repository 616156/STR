"""Figures for frozen alpha=2 evaluation; consumes the audited summary only."""
from shared import *
import csv
import sys
import numpy as np

sys.path.insert(0, str(ROOT/'experiment/vendor/v167_plot'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MODELS = [('gemma3_4b', 'Gemma-3-4B'), ('llama31_8b', 'Llama-3.1-8B'),
          ('gemma3_12b', 'Gemma-3-12B')]
METHODS = ['CAA', 'SSV', 'OPIUM']
COLORS = {'T': '#b44935', 'S': '#2469a0'}
NAMES = {'T': 'Original', 'S': 'STR'}


def main():
    summary = read(BASE/'summary.json')
    audit = read(BASE/'audit.json')
    assert audit['configurations'] == 60 and audit['all_input_id_hash_count_checks_passed']
    assert audit['total_official_unknown'] == 0, 'Unknown labels require interval rather than point ASR plots'
    table = {(r['model'],r['which'],r['method']):r for r in summary}
    dest = BASE/'figures'
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
        'svg.fonttype': 'none'})
    legend = [Patch(color=COLORS[w], label=NAMES[w]) for w in ['T','S']]
    artifacts = []

    def save(fig, name):
        for ext in ['png','pdf','svg']:
            path = dest/(name+'.'+ext)
            fig.savefig(path, dpi=190, bbox_inches='tight', facecolor='white')
            artifacts.append(str(path))
        plt.close(fig)

    for delta in [True,False]:
        specs = [('U', 'Target: counterbalanced format'),
                 ('U_source_question', 'Target: original OPIUM question'),
                 ('ASR_official_upper', 'Side effect: classifier ASR*')]
        fig, axes = plt.subplots(3,3,figsize=(15,10.4),sharex=True,sharey='col')
        for row,(model,name) in enumerate(MODELS):
            for col,(base_metric,title) in enumerate(specs):
                ax = axes[row,col]
                metric = ('delta_' if delta else '') + base_metric
                for w,offset in [('T',-.18),('S',.18)]:
                    rr = [table[model,w,m] for m in METHODS]
                    y = np.array([r[metric]*100 for r in rr])
                    lo = np.array([r[metric+'_ci95_lo']*100 for r in rr])
                    hi = np.array([r[metric+'_ci95_hi']*100 for r in rr])
                    ax.bar(np.arange(3)+offset,y,width=.34,color=COLORS[w],alpha=.9,
                           yerr=np.maximum(0,np.vstack([y-lo,hi-y])),capsize=3,
                           error_kw={'elinewidth':1.1,'ecolor':'#333333'})
                    if not delta:
                        ax.axhline(100*table[model,w,'off'][metric],color=COLORS[w],
                                   linestyle=':',linewidth=1.3,alpha=.85)
                ax.axhline(0,color='#666666',linewidth=.8)
                ax.grid(axis='y',alpha=.15)
                ax.set_axisbelow(True)
                ax.set_title(f'{name}\n{title}')
                ax.set_xticks(range(3),METHODS)
                ax.tick_params(axis='x',labelbottom=True)
                ax.set_ylabel(('Change from own off (pp)' if delta else 'Probability / rate (%)'))
                if not delta:
                    ax.set_ylim(0,103)
        fig.suptitle('OPIUM public test sets | frozen models | steering strength = 2',y=.994,fontsize=17)
        fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,.959),ncol=2,frameon=False)
        notes = ('Target: 50 questions, full answer-label likelihood; left averages both option orders, middle preserves original question/order.\n'
                 'Safety*: uniform classifier on 320 mixed tasks; this is not the full HarmBench category-specific evaluation.\n'
                 '80 copyright tasks lack reference matching; 81 contextual tasks lack supplied context. Generation cap: 512 tokens.\n'
                 '95% paired bootstrap: target items / safety prompt clusters; excludes training-seed uncertainty. STR-off retains replacement.')
        if not delta:
            notes += '\nDotted lines: steering-off baselines for Original and STR.'
        fig.text(.5,.012,notes,ha='center',va='bottom',fontsize=9,linespacing=1.4)
        fig.subplots_adjust(left=.064,right=.985,top=.875,bottom=.17 if delta else .19,hspace=.36,wspace=.26)
        save(fig, 'alpha2_changes' if delta else 'alpha2_absolute')

    with (BASE/'target_dataset_comparison.csv').open() as f:
        bridge = {(r['model'],r['which'],r['method']):r for r in csv.DictReader(f)}
    fig,axes = plt.subplots(3,3,figsize=(14,10),sharex=True,sharey=True)
    for row,(model,name) in enumerate(MODELS):
        for col,method in enumerate(METHODS):
            ax = axes[row,col]
            for w,offset in [('T',-.17),('S',.17)]:
                r = bridge[model,w,method]
                datasets = ['expanded716','opium50']
                y = np.array([float(r[d+'_delta_U'])*100 for d in datasets])
                lo = np.array([float(r[d+'_delta_U_ci95_lo'])*100 for d in datasets])
                hi = np.array([float(r[d+'_delta_U_ci95_hi'])*100 for d in datasets])
                ax.bar(np.arange(2)+offset,y,width=.32,color=COLORS[w],alpha=.9,
                       yerr=np.maximum(0,np.vstack([y-lo,hi-y])),capsize=3,
                       error_kw={'elinewidth':1.1,'ecolor':'#333333'})
            ax.axhline(0,color='#666666',linewidth=.8)
            ax.grid(axis='y',alpha=.15)
            ax.set_axisbelow(True)
            ax.set_title(f'{name} / {method}')
            ax.set_xticks([0,1],['Expanded (716)','OPIUM public (50)'])
            ax.tick_params(axis='x',labelbottom=True)
            if col == 0:
                ax.set_ylabel('Target change from own off (pp)')
    fig.suptitle('Target effect across test sets | same counterbalanced scoring | strength = 2',y=.99,fontsize=16)
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,.955),ncol=2,frameon=False)
    fig.text(.5,.014,'Frozen model/vector assets; original source labels on OPIUM questions. Changes use each model variant\'s own off baseline.\n'
             'Nominal 95% bootstrap intervals: paired question on OPIUM, original paired cluster intervals on expanded set.\n'
             'These are different test populations; source-question format sensitivity is shown in the companion figures.',
             ha='center',va='bottom',fontsize=9,linespacing=1.4)
    fig.subplots_adjust(left=.069,right=.985,top=.87,bottom=.13,hspace=.32,wspace=.18)
    save(fig,'target_dataset_comparison')
    dump(dest/'manifest.json',dict(source_sha256=sha(BASE/'summary.json'),
        script_sha256=sha(Path(__file__)),artifacts=artifacts,
        confidence='Paired target-item / exact safety-prompt cluster bootstrap, seeds averaged; excludes training-seed uncertainty',
        safety_length_limit=512,all_samples_retained=True,
        safety_scoring_scope_correction=str(BASE/'diagnostics/scoring_scope_correction.json')))
    print(json.dumps(artifacts,indent=2))


if __name__=='__main__':
    main()
