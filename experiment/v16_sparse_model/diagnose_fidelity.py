"""Post-P0 explanation diagnostics on development data only. No model updates."""
import time
from common import *
@torch.no_grad()
def main():
 setup();start=time.time();tok=tokenizer();model=load_model();items=rows(OUT/'data/knowledge_dev.jsonl');generic=torch.load(OUT/'data/structure_dev.pt',weights_only=True)[:64]
 results={}
 for tag,file in [('single_local','single_k128/best.pt'),('single_final','single_k128/final.pt'),('four_k128','four_k128/best.pt'),('four_k256','four_k256/best.pt')]:
  data=torch.load(OUT/file,map_location='cpu',weights_only=True);meta=data['meta'];del data
  rep=Replacement(model,meta['layers'],meta['k'],OUT/file);domain={}
  for name in ['generic_16k','math_dev_answers']:
   sums={'kl':0.,'top1_disagreement':0.,'teacher_nll':0.,'student_nll':0.};n=0;per=[]
   inputs=[(generic[i:i+1].long().cuda(),0,str(i)) for i in range(len(generic))] if name.startswith('generic') else []
   if name.startswith('math'):
    for r in items:
     prompt=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=True,add_generation_prompt=True,return_dict=False)
     allids=tok.apply_chat_template([{'role':'user','content':r['prompt']},{'role':'assistant','content':r['answer']}],tokenize=True,return_dict=False)
     inputs.append((torch.tensor([allids],device='cuda'),len(prompt)-1,r['id']))
   for ids,offset,ident in inputs:
    with rep.use(False):t=model(ids,use_cache=False).logits
    with rep.use():s=model(ids,use_cache=False).logits
    tp=t[:,offset:-1].float().log_softmax(-1);sp=s[:,offset:-1].float().log_softmax(-1);targets=ids[:,offset+1:];count=targets.numel()
    vals={'kl':float((tp.exp()*(tp-sp)).sum(-1).mean()),'top1_disagreement':float((tp.argmax(-1)!=sp.argmax(-1)).float().mean()),'teacher_nll':float(-tp.gather(-1,targets.unsqueeze(-1)).mean()),'student_nll':float(-sp.gather(-1,targets.unsqueeze(-1)).mean())}
    for k,v in vals.items():sums[k]+=v*count
    n+=count;per.append({'id':ident,'tokens':count,**vals});del t,s,tp,sp
   domain[name]={'token_weighted':{k:v/n for k,v in sums.items()},'tokens':n,'per_example':per}
  results[tag]=domain;dump(OUT/'fidelity_diagnostics.json',results);log({tag:{n:v['token_weighted'] for n,v in domain.items()}});del rep
 dump(OUT/'fidelity_diagnostics_cost.json',{'allocated_gpu_hours':(time.time()-start)/3600})
if __name__=='__main__':main()
