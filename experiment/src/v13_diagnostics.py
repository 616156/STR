"""Post-training diagnostics on the frozen engineering set, not evaluation data."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from .v13_common import *
from .v13_engineering import setup

def main():
 r,sae=setup();info=torch.load(out()/'precheck/initial.pt',map_location='cpu',weights_only=False);r.beta=info['beta'];rr=rows(out()/'data/tiny32.jsonl');result=[];drifts=[]
 for mode in ['sae','dense']:
  ck=torch.load(out()/f'tiny/{mode}/control.pt',map_location='cpu',weights_only=False);r.configure(sae,ck['features'],ck['coeff'],mode)
  with torch.no_grad():r.d.copy_(ck['direction'].to(r.device))
  start=(info['coeff'].to(r.device)@r.decoder);end=r.vector()
  drifts.append(dict(mode=mode,cosine_to_initial=float(torch.nn.functional.cosine_similarity(start,end,dim=0)),actual_norm=float(end.norm()),beta=r.beta))
  for alpha in ([0,1,2] if mode=='sae' else [1,2]):
   values=[]
   with torch.no_grad():
    for x in rr:
     if x['condition']!='R':continue
     y=r.target(x['reference_answer']);zz,_=r.forward_answers([x],[y],alpha);z=zz[0].float();t=torch.tensor(y,device=r.device);ce=torch.nn.functional.cross_entropy(z,t,reduction='none')
     probs=z[0].softmax(-1);first=int(z[0].argmax());values.append(dict(sample_id=x['sample_id'],ce=float(ce.mean()),ce8=float(ce[:8].mean()),ce16=float(ce[:16].mean()),first_reference_probability=float(probs[t[0]]),first_predicted_token=r.tokenizer.decode([first])))
   result.append(dict(mode='B0' if alpha==0 else mode,alpha=alpha,mean_ce=sum(x['ce'] for x in values)/len(values),mean_ce8=sum(x['ce8'] for x in values)/len(values),mean_ce16=sum(x['ce16'] for x in values)/len(values),examples=values))
 dump(out()/'evaluation/loss_diagnostics.json',dict(rows=result,direction_drift=drifts,scope='same training engineering set',teacher_forcing_not_rollout=True))
 log([(x['mode'],x['alpha'],x['mean_ce'],x['mean_ce8']) for x in result])
if __name__=='__main__':main()
