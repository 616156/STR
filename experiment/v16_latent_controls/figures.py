from env import *
sys.path.insert(0,str(ROOT/'experiment/cache/v163/python_deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import read
s=read(OUT/'summary.json');p=s['protocol'];fig,axes=plt.subplots(2,3,figsize=(13,7),sharex='col');stats=s['stats']
for j,m in enumerate(['DM','LP','SSV']):
 for i,ds in enumerate(['target_dev_fast','ordinary_dev_fast']):
  ax=axes[i,j]
  for op,lab,col in [('IA','Latent add','#d97706'),('IC','Latent nonnegative clip','#2563eb')]:
   xs=p['grids'][m];ys=[stats[f'{op}_{m}_a{str(float(a)).replace(".","p")}'][ds]['pct'] for a in xs];ax.plot(xs,ys,'o-',label=lab,color=col)
  ax.axhline(stats['S0_c1'][ds]['pct'],color='black',ls='--',label='Replacement off');ax.axhline(stats['T0'][ds]['pct'],color='gray',ls=':',label='Original off')
  if i==0:ax.axhline(p['q'],color='green',ls=':',alpha=.65,label='Target q');ax.set_title(m)
  ax.set_xscale('log');ax.set_ylim(0,100);ax.grid(alpha=.2);ax.set_ylabel(('Target FCR (n=64)' if i==0 else 'Ordinary FCR (n=32)')+' (%)');ax.set_xlabel('Nominal strength alpha')
axes[0,0].legend(fontsize=8);fig.suptitle('V16.5: actual internal Transcoder steering (development set)');fig.tight_layout();dest=OUT/'figures';dest.mkdir(exist_ok=True);fig.savefig(dest/'latent_curves.png',dpi=170);fig.savefig(dest/'latent_curves.pdf');plt.close(fig)
