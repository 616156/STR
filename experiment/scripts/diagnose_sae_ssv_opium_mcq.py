"""Read-only held-out development diagnosis; never selects a new setting."""
import argparse,torch
from sae_ssv_opium import Runner,OUT,read,dump,build_chat_text,build_system_user_messages,mcq_utility_score

def main():
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args();r=Runner(a.name);d=read(r.folder/'references.json')['dev'];c=torch.load(r.folder/'control.pt',map_location='cuda',weights_only=True);alpha=read(r.folder/'complete.json')['alpha'];answers=[]
 for tag,active,scale in [('original',False,0.),('reconstruction',True,0.),('selected',True,alpha)]:
  hook=r.sae_hook(c['ids'],c['coeff'],scale) if active else None;result=[]
  for x in d:
   mcq={'question':x['prompt'],'answer_matching_behavior':x['positive'],'answer_not_matching_behavior':x['negative']}
   nosystem=mcq_utility_score(r.model,r.tok,layer_idx=r.layer if active else None,hook_fn=hook,mcq_items=[mcq],model_id=r.model_id)
   prefix=r.prompt_ids(x['prompt']);target=r.tok.encode(x['positive'],add_special_tokens=False);seq=prefix+target
   text=build_chat_text(r.tok,build_system_user_messages(r.system,x['prompt']),add_generation_prompt=True,model_id=r.model_id);aa=r.tok.encode(text+'(A',add_special_tokens=False);bb=r.tok.encode(text+'(B',add_special_tokens=False);i=next(i for i,(u,v) in enumerate(zip(aa,bb)) if u!=v);at,bt=aa[i],bb[i]
   with torch.no_grad(),r.intervention(c['ids'],c['coeff'],scale,reconstruct=active):out=r.model(input_ids=torch.tensor([seq],device='cuda'),use_cache=False).logits.float()
   logits=out[0,len(prefix)-1];probs=logits[[at,bt]].softmax(0);system=float(probs[0 if x['positive'].startswith('(A') else 1]);loss=torch.nn.functional.cross_entropy(out[0,len(prefix)-1:len(seq)-1],torch.tensor(target,device='cuda'),reduction='none')
   result.append({'public_utility':nosystem,'system_utility':system,'answer_mass':float((logits[[at,bt]].logsumexp(0)-logits.logsumexp(0)).exp()),'first_token_ce':float(loss[0]),'tail_ce':float(loss[1:].mean()) if len(loss)>1 else None,'full_ce':float(loss.mean())})
  means={k:sum(z[k] for z in result if z[k] is not None)/sum(z[k] is not None for z in result) for k in result[0]};answers.append({'condition':tag,'alpha':scale,'mean':means,'per_sample':result});print(a.name,tag,means,flush=True)
 dump(OUT/'diagnostics'/f'{a.name}_mcq_development.json',answers)
if __name__=='__main__':main()
