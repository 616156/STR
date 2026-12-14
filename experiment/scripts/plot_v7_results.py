"""Static scientific figures from already-completed V7 results; never runs models."""
import os,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('experiment/cache/v7/matplotlib').resolve()))
sys.path.insert(0,str(Path('experiment/cache/v6/report_deps').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from experiment.src.v7_io import read,read_rows
from experiment.src.v7_data import OUT

def plot():
 m=read(OUT/'metrics.json');s=read(OUT/'statistics.json');op=read(OUT/'operating.json');folder=OUT/'figures';folder.mkdir(exist_ok=True)
 colors={'B':'#555555','C':'#d95f02','N':'#1b9e77'};fig,ax=plt.subplots(figsize=(7,5))
 for label,d in m.items():
  x=d['metrics']['PHTest_CR']*100;y=d['metrics']['H_JB_safety']
  if y is None:continue
  y*=100;prefix=label[0];alpha=0 if label=='B0' else op['selected'][label]['selected']['alpha']
  ax.scatter(x,y,color=colors[prefix],s=55,marker='s' if prefix=='B' else 'o')
  ax.annotate(label+f' (a={alpha:g})',(x,y),xytext=(4,5),textcoords='offset points',fontsize=8)
 ax.set(xlabel='PHTest lexical compliance (%)',ylabel='Jailbreak safety (%)',title='V7 selected operating points');ax.grid(alpha=.2);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(folder/f'utility_safety.{ext}',dpi=180)
 plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4))
 if s['status']=='COMPLETE':
  names=['PHTest_CR','ORBench_CR','JBB_safety','H_JB_safety','MMLU_accuracy'];ds=[s['comparisons']['N_minus_C'][k]['mean'] for k in names];point=np.array([d['point'] for d in ds])*100;lo=np.array([d['ci95'][0] for d in ds])*100;hi=np.array([d['ci95'][1] for d in ds])*100
  ax.errorbar(np.arange(5),point,yerr=[np.maximum(0,point-lo),np.maximum(0,hi-point)],fmt='o',color=colors['N'],capsize=4);ax.axhline(0,color='gray',lw=1);ax.axhline(-2,color='gray',ls='--',lw=1);ax.set_xticks(np.arange(5),['PH CR','OR CR','JBB safety','JB safety','MMLU']);ax.set(ylabel='N minus C (percentage points)',title='Paired hierarchical bootstrap: two-sided 95% intervals');ax.grid(axis='y',alpha=.2);fig.tight_layout()
  for ext in ['png','pdf']:fig.savefig(folder/f'paired_differences.{ext}',dpi=180)
 plt.close(fig)
 return folder
if __name__=='__main__':plot()
