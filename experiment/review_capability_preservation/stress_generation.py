from cap_common import *
import argparse,time,torch
from runner import runtime,FiniteLogits
from transformers import LogitsProcessorList
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--batch',type=int,required=True);a=p.parse_args();meta,e=runtime(a.model);cfg={'which':'S','method':'CAA','seed':42,'alpha':8};t,m,pair,c=e.install(cfg);c.reset_generation();c.audit_enabled=False
s=e.chat(t,'For this engineering memory test, continue listing simple integer numbers in order. '+('One two three four five six seven eight nine ten. '*40));s=s[:256];assert len(s)==256;ids,att=e.pad(t,[s]*a.batch);torch.cuda.reset_peak_memory_stats();start=time.time()
try:
 with torch.inference_mode():out=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=2048,min_new_tokens=2048,do_sample=False,pad_token_id=t.pad_token_id,logits_to_keep=1,logits_processor=LogitsProcessorList([FiniteLogits()]))
 torch.cuda.synchronize();result={'pass':True,'model':a.model,'which':'S','seed':42,'alpha':8,'batch':a.batch,'prompt_tokens':256,'forced_new_tokens':2048,'peak_gib':torch.cuda.max_memory_allocated()/2**30,'seconds':time.time()-start,'output_shape':list(out.shape)}
except torch.OutOfMemoryError as ex:result={'pass':False,'failure':'OOM','model':a.model,'batch':a.batch,'peak_gib':torch.cuda.max_memory_allocated()/2**30,'seconds':time.time()-start,'error':str(ex)}
dump(BASE/'pilots'/f'stress_{a.model}_b{a.batch}.json',result);log(result)
