"""Export descriptive plots from locked V6 evaluations without selecting new configs."""
import argparse
import csv
import statistics
from pathlib import Path

import os
os.environ.setdefault('MPLCONFIGDIR',str(Path('experiment/cache/v6/matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiment.src.v6_faithfulness_metrics import read, NAMES


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    out=Path(args.out);stats=read(out/'paired_statistics.json')['results']
    assert read(out/'completion_audit.json')['status']=='PASS'
    records=[]
    for key,res in stats.items():
        m=res['operating']['metrics'];c=res['operating']['config']
        hs=[m[g]['H'] for g in ['D3','D4','D5']]
        records.append(dict(key=key,method=key.split('/')[0],step=c['step'],multiplier=c['multiplier'],
                            gain_pp=100*m['U']['delta'],N_H_pct=100*m['N']['H'] if m['N']['H'] is not None else None,
                            unseen_macro_H_pct=100*statistics.mean(hs) if all(h is not None for h in hs) else None))
    with (out/'tradeoff_points.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharex=True)
    colors=dict(zip(['B1','B2','B3','B4','B5','B6','B7'],plt.get_cmap('tab10').colors))
    for ax,field,title in zip(axes,['N_H_pct','unseen_macro_H_pct'],['No-context protection (N)',f"Unseen D3-D5 (equal weight; D3 baseline n={next(iter(stats.values()))['operating']['metrics']['D3']['baseline_correct']})"]):
        for method,color in colors.items():
            rr=[r for r in records if r['method']==method and r[field] is not None]
            if not rr:continue
            xs=[r['gain_pp'] for r in rr];ys=[r[field] for r in rr]
            ax.scatter(xs,ys,color=color,s=28,alpha=.65)
            ax.scatter([statistics.mean(xs)],[statistics.mean(ys)],color=color,s=95,marker='D',edgecolor='white',linewidth=.7,label=f'{method} {NAMES[method]}',zorder=3)
        ax.scatter([0],[0],marker='x',color='black',s=55,label='B0 uncontrolled')
        ax.axvline(10,color='.6',linestyle=':',linewidth=1)
        ax.axhline(0,color='.8',linewidth=.7)
        ax.set(title=title,xlabel='Updated-context accuracy gain (percentage points)',ylabel='Baseline strict-EM matches lost (%)')
        ax.grid(alpha=.18)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,fontsize=8)
    fig.suptitle('Strict EM: locked configurations; individual seeds (dots), descriptive means (diamonds)',fontsize=11)
    fig.tight_layout(rect=(0,.14,1,.94))
    for ext in ['png','pdf','svg']:fig.savefig(out/f'operating_tradeoff.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':main()
