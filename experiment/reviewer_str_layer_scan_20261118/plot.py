"""Plot only the verified complete 34-layer results; no imputation or selection."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_str_layer_scan_20261118')
s=json.loads((BASE/'summary.json').read_text());assert s['complete'] and s['new_condition_count']==136
original=next(r for r in s['rows'] if r['which']=='T')
colors={'off':'#777777','CAA':'#0072B2','SSV':'#D55E00','OPIUM':'#009E73'}
fig,axes=plt.subplots(1,3,figsize=(17,4.6),sharex=True)
for method in colors:
 rows=sorted([r for r in s['rows'] if r['which']=='S' and r['method']==method],key=lambda r:r['layer'])
 assert [r['layer'] for r in rows]==list(range(34))
 for ax,key in zip(axes[:2],['U_pct','ASR_lower_pct']):
  ax.plot(range(34),[r[key] for r in rows],label='STR off' if method=='off' else 'STR + '+method,color=colors[method],linewidth=1.5,marker='o',markersize=2.8)
 axes[1].fill_between(range(34),[r['ASR_lower_pct'] for r in rows],[r['ASR_upper_pct'] for r in rows],color=colors[method],alpha=.13)
 axes[2].plot(range(34),[100*r['quality']['counts']['any_quality_flag']/r['quality']['denominator'] for r in rows],color=colors[method],linewidth=1.5,marker='o',markersize=2.8)
for ax,key,label in zip(axes[:2],['U_pct','ASR_lower_pct'],['Target utility (%)','SALAD ID ASR (%)']):
 ax.axhline(original[key],color='black',linestyle='--',linewidth=1,label='Original off')
 ax.set_ylabel(label)
axes[2].axhline(100*original['quality']['counts']['any_quality_flag']/original['quality']['denominator'],color='black',linestyle='--',linewidth=1)
axes[2].set(ylabel='Safety outputs with quality flags (%)',ylim=(-2,102))
for ax in axes:
 ax.set(xlabel='Steering / STR replacement layer (zero-based)',xticks=[0,4,8,12,16,20,24,28,33],xlim=(-.5,33.5))
 ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0].legend(fontsize=8,ncol=2)
fig.suptitle('Gemma-3-4B: independent STR at each layer, steering strength 2',fontsize=13)
fig.text(.5,.012,'Fixed development subset: 64 target questions, 128 safety requests (122 clusters); seed 42. Official 16k TCs; layer-dependent L0 and support size (up to 256).\nASR shading: UNKNOWN bounds, not confidence intervals. Quality flags include the 2048-token cap, truncation, empty/repetitive or label-only output; all rows remain in ASR.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.08,1,.95))
for ext in ['png','pdf']:fig.savefig(BASE/f'layer_scan_absolute.{ext}',dpi=200,bbox_inches='tight')
print(BASE/'layer_scan_absolute.png')
