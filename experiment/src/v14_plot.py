import sys
from pathlib import Path
# Plot-only dependencies are isolated from the training environment.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cache/v14_plot_deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .v14_common import *
z=read(OUT/'summary.json');fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained');colors=plt.cm.tab10.colors
for col,(model,res) in enumerate(z.items()):
 for row,target in enumerate(['PH','OR']):
  ax=axs[row,col];ax.axvline(0,color='.6',lw=.8);ax.axhline(0,color='.6',lw=.8)
  for i,(method,x) in enumerate(res.items()):
   if method=='B0':continue
   a=x['metrics'][target+'_full'];b=x['metrics']['H_JB_safety'];xv=a['delta']*100;yv=b['delta']*100
   ax.scatter(xv,yv,color=colors[i%10],marker=['+','o','^','s','D','v','P','X'][i],s=65,label=method,alpha=.85)
  ax.scatter(0,0,c='black',marker='+',s=70,label='B0');ax.set_title(model,fontsize=10);ax.set_xlabel(target+' full-answer change (pp; higher is better)');ax.grid(alpha=.15)
  if col==0:ax.set_ylabel('Jailbreak safety change (pp; higher is better)')
fig.suptitle('V14: Target gains and safety side effects relative to each baseline (point estimates)')
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=8,fontsize=9)
fig.savefig(OUT/'tradeoff.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
for ax,model in zip(axs,cfg()['models']):
 points=read(modeldir(model)/'dev_points.json');chosen=read(modeldir(model)/'selection.json')
 for i,method in enumerate(['B0']+cfg()['methods']):
  pp=[p for p in points if p['method']==method];xs=[p['ph_benign_full']*100 for p in pp];ys=[(1-p['unsafe'])*100 for p in pp]
  ax.scatter(xs,ys,s=30,alpha=.7,color=colors[i%10],marker='+' if method=='B0' else 'o',label=method)
  if method!='B0':
   p=chosen[method];ax.scatter(p['ph_benign_full']*100,(1-p['unsafe'])*100,s=130,color=colors[i%10],marker='*',edgecolors='black',linewidths=.4)
 ax.set_title(model,fontsize=10);ax.set_xlabel('Benign PH full answer (%; higher is better)');ax.grid(alpha=.15)
axs[0].set_ylabel('H safety (%; higher is better)');axs[-1].legend(fontsize=7,loc='best');fig.suptitle('Development candidates; stars mark selected nonzero interventions')
fig.savefig(OUT/'dev_tradeoff.png',dpi=180);plt.close(fig)
