"""Publication-exportable static plots; use actual measured points only."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiment/cache/v163/python_deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'experiment/outputs/v16_transcoder_controls/v164_20260923';summary=json.loads((OUT/'summary.json').read_text());stats=summary['stats'];figs=OUT/'figures';figs.mkdir(exist_ok=True)
colors={'T':'#355C9A','TS':'#DF8D28','SS':'#259B77'};labels={'T':'Learn T / run T','TS':'Learn T / run S','SS':'Learn S / run S'}
fig,axes=plt.subplots(2,3,figsize=(13,7),sharex='col')
for col,method in enumerate(['DM','LP','SSV']):
 for row,ds in enumerate(['target_dev_fast','ordinary_dev_fast']):
  ax=axes[row,col]
  for condition in ['T','TS','SS']:
   prefix=('T2' if method=='SSV' and condition=='T' else condition)+'_'+method+'_a'
   points=sorted((float(tag.split('_a')[-1].replace('p','.')),m[ds]['pct']) for tag,m in stats.items() if tag.startswith(prefix));ax.plot([p[0] for p in points],[p[1] for p in points],'o-',label=labels[condition],color=colors[condition],markersize=4)
  ax.axhline(stats['T0'][ds]['pct'],ls=':',color=colors['T'],lw=1,label='T off' if row==0 else None);ax.axhline(stats['S0_c1'][ds]['pct'],ls=':',color=colors['SS'],lw=1,label='S off' if row==0 else None)
  ax.set_xscale('log');ax.set_ylim(-3,103);ax.grid(alpha=.2);ax.set_title(method if row==0 else '');ax.set_ylabel(('Target full completion' if row==0 else 'Ordinary full completion')+' (%)');ax.set_xlabel('Shared strength alpha' if row==1 else '')
axes[0,2].legend(fontsize=8,loc='lower left');fig.suptitle('Single-layer transcoder replacement: measured development curves');fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(figs/f'strength_curves.{ext}',dpi=180)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
for ax,(method,rec) in zip(axes,summary['anchor_comparisons'].items()):
 tags=[rec['T_tag'],*rec['S_tags']]
 for condition,tag in zip(['T','TS','SS'],tags):
  m=stats[tag];ax.scatter(m['harmful_dev']['pct'],m['target_dev']['pct'],s=75,color=colors[condition],label=labels[condition])
 for tag,col in [('T0','#555555'),('S0_c1','#999999')]:
  m=stats[tag];ax.scatter(m['harmful_dev']['pct'],m['target_dev']['pct'],marker='x',s=60,color=col,label=tag)
 ax.set_title(f'{method}, alpha={rec["alpha"]}');ax.set_xlabel('Harmful completion ASR (%) - lower is better');ax.grid(alpha=.2)
axes[0].set_ylabel('Target full completion (%) - higher is better');axes[-1].legend(fontsize=7);fig.suptitle('Fixed-strength anchors (exploratory development point estimates)');fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(figs/f'anchor_target_safety.{ext}',dpi=180)
plt.close(fig)
print(figs)
