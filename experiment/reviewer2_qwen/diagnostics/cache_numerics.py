"""Synthetic-only BF16 full-prefix versus incremental numerical diagnostic."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models/qwen3_8b'))
from core import *
setup();t,m,_=base_load('T');result={};seq=chat(t,'Explain what photosynthesis is.');ids=torch.tensor([seq[-8:]],device='cuda');mask=torch.ones_like(ids)
@torch.no_grad()
def measure(c):
 full=m(input_ids=ids,attention_mask=mask,use_cache=False).logits.float();cache=None;parts=[]
 for i in range(ids.shape[1]):
  o=m(input_ids=ids[:,i:i+1],attention_mask=mask[:,:i+1],past_key_values=cache,use_cache=True);cache=o.past_key_values;parts.append(o.logits.float())
 inc=torch.cat(parts,1);lp=full.log_softmax(-1);lq=inc.log_softmax(-1);p=lp.exp();top=full.topk(2,-1).values;different=full.argmax(-1)!=inc.argmax(-1)
 return {'max_abs':float((full-inc).abs().max()),'mean_abs':float((full-inc).abs().mean()),'argmax_agreement':float((~different).float().mean()),'mean_KL_full_to_incremental':float((p*(lp-lq)).sum(-1).mean()),'max_KL_full_to_incremental':float((p*(lp-lq)).sum(-1).max()),'different_positions':different.nonzero().tolist(),'full_top2_margins_at_different_positions':(top[...,0]-top[...,1])[different].tolist()}
c=attach(m,None,'T');result['T_off']=measure(c);c.vector=2*project(c,torch.load(direction_path('T'),weights_only=True)['CAA'].cuda(),binding()['b']);result['T_CAA_alpha2']=measure(c);c.close()
pair=Pair(m,1);pair.install_independent();support=torch.load(OUT/'support.pt',weights_only=True);c=attach(m,pair,'F',support);result['F_off']=measure(c);c.vector=2*project(c,torch.load(direction_path('F'),weights_only=True)['CAA'].cuda(),binding()['b']);result['F_CAA_alpha2']=measure(c);c.close()
result['settings']={'synthetic_only':True,'tokens':ids.shape[1],'dtype':'bfloat16','attention':'sdpa','no_weights_modified':True,'script_sha256':sha(__file__)}
dump(OUT/'audits/cache_numerics.json',result);log(result)
