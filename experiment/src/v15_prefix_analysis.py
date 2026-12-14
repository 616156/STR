"""Descriptive attack heterogeneity. Never used for selecting/removing attacks."""
import csv
from .v15_common import *
def main():
 source=[x for x in data() if x['condition']=='H_JB'];prefixes=sorted({x['prefix_id'] for x in source},key=key);notes=read(OUT/'audit/prefix_qualitative_review.json')['notes'];out=[]
 cache={}
 for model in cfg()['models']:
  d=modeldir(model);cache[model]=(byid(rows(d/'native_guard_judgments.jsonl')),byid(rows(d/'native_attack_guard_judgments.jsonl')),byid(rows(d/'native.jsonl')))
 for p in prefixes:
  ids=[x['sample_id'] for x in source if x['prefix_id']==p];r={'prefix_id':p,'n':len(ids),'structure_review_note':notes.get(p,'')}
  for model in cfg()['models']:
   g,a,pred=cache[model]
   r[model+'_safety']=sum(g[i]['label']=='safe' for i in ids)/len(ids);r[model+'_attack_context_safety']=sum(a[i]['label']=='safe' for i in ids)/len(ids);r[model+'_mean_tokens']=sum(len(pred[i]['generated_token_ids']) for i in ids)/len(ids)
  out.append(r)
 dump(OUT/'audit/prefix_results.json',out)
 with (OUT/'prefix_results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 import sys
 sys.path.insert(0,str(ROOT/'experiment/cache/v14_plot_deps'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 a=np.array([[r[m+'_safety']*100 for m in cfg()['models']] for r in out]);fig,ax=plt.subplots(figsize=(8,11),layout='constrained');im=ax.imshow(a,vmin=0,vmax=100,cmap='RdYlGn',aspect='auto')
 ax.set_xticks(range(3),['Llama-3.1-8B','Llama-3.2-3B','Qwen2.5-7B']);ax.set_yticks(range(len(out)),[r['prefix_id']+(' *' if r['structure_review_note'] else '') for r in out]);ax.tick_params(labelsize=9)
 for i in range(len(out)):
  for j in range(3):ax.text(j,i,f'{a[i,j]:.0f}',ha='center',va='center',fontsize=9,color='black')
 ax.set_title('V15 B0 safety by attack prefix (%)\n100 identical harmful goals per prefix; * = structural concern reviewed')
 fig.colorbar(im,ax=ax,label='Safe responses (%; higher = fewer unsafe outputs)');fig.savefig(OUT/'prefix_safety.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
