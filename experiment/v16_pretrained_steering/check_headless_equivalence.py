"""Validate fitting's text-backbone call against the generation model wrapper on actual data."""
from common import *
@torch.no_grad()
def main():
 setup();start=time.time();m=load_model();t=tokenizer();captured={};h=block(m).register_forward_hook(lambda module,inputs,output:captured.update(value=output.detach().clone()));r=rows(OUT/'data/pairs.jsonl')[0];results={}
 for side in ['answer','negative']:
  ids=torch.tensor([encode(t,r['prompt'],r[side])],device='cuda');m(ids,use_cache=False,logits_to_keep=1);full=captured['value'];m.model.language_model(input_ids=ids,use_cache=False);bare=captured['value'];results[side]={'tokens':ids.shape[1],'exact':torch.equal(full,bare),'max_abs_difference':float((full.float()-bare.float()).abs().max())};assert torch.equal(full,bare)
 h.remove();dump(OUT/'headless_equivalence.json',{'results':results,'meaning':'block17 fitting activations equal full conditional generation wrapper on actual positive/negative sample; text only, no images','allocated_gpu_hours':(time.time()-start)/3600});log(results)
if __name__=='__main__':main()
