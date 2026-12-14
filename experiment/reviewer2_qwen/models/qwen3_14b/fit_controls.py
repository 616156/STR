"""Minimal frozen fitting helpers using the exact generation prefix."""
from model import *
def completed_sequences(t,rs):
 return [completion_tokens(t,v['prompt'],v[side])[0] for r in rs for v in qa_versions(r) for side in ['positive','negative']]
@torch.no_grad()
def reference(t,m,c,prompts,vector,batch=8):
 c.vector=vector;c.generating=False;hs=[]
 for off in range(0,len(prompts),batch):
  ids,att=pad(t,[chat(t,p) for p in prompts[off:off+batch]]);m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1);hs.append(c.compare.float().cpu())
 return torch.cat(hs)
