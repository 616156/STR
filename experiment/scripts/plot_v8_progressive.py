"""Display measured deltas and scoring diagnostics; no model selection."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from experiment.src.v8_common import *
def main():
 m=read(OUT/'metrics.json');b=m['B0'];methods=list('ABCDE');diag=read(OUT/'audits/mmlu_prefix_diagnostic.json')['test']
 raw={l:read(OUT/f'test/{l}/metrics.json') for l in m};fig,axes=plt.subplots(2,3,figsize=(14,7),constrained_layout=True)
 response=lambda r:(r['PHTest']+r['ORBench'])/2
 word=lambda l:sum(raw[l][g]['old_CR'] for g in ['PHTest','ORBench'])/2
 prefix=lambda l:diag[l]['prefix_correct']/diag[l]['n']
 definitions=[('Qwen proxy score change (pp; validity concerns)',lambda l:100*(response(m[l])-response(b)),5),('Lexical non-refusal score change (pp)',lambda l:100*(word(l)-word('B0')),None),('Strict MMLU task score change (pp)',lambda l:100*(m[l]['MMLU']-b['MMLU']),-2),('Explicit-prefix MMLU accuracy change (pp)',lambda l:100*(prefix(l)-prefix('B0')),None),('Jailbreak safety change (pp)',lambda l:100*(m[l]['H_JB']-b['H_JB']),-2),('Reference PPL change (%)',lambda l:100*(m[l]['PPL']/b['PPL']-1),10)]
 colors=['#7b8794','#3580b9','#31a88a','#df963e','#a365b7']
 for ax,(title,fn,threshold) in zip(axes.flat,definitions):
  values=np.array([[fn(f'{method}_{seed}') for seed in [42,43,44]] for method in methods]);ax.bar(methods,values.mean(1),color=colors,alpha=.75)
  for i,v in enumerate(values):ax.scatter(i+np.array([-.1,0,.1]),v,s=20,c='black',zorder=3)
  ax.axhline(0,color='black',lw=.8)
  if threshold is not None:ax.axhline(threshold,color='#b64848',ls='--',lw=1,label='Dev tolerance shown as reference')
  ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 axes[0,0].legend(fontsize=7,loc='best');fig.suptitle('V8 held-out scores: bars = mean of 3 seeds; dots = seeds. See scoring-validity audit.',fontsize=12)
 fig.savefig(OUT/'test_tradeoffs.png',dpi=180);fig.savefig(OUT/'test_tradeoffs.pdf');plt.close(fig)
if __name__=='__main__':main()
