"""Prompt/reference-only post-hoc audit; main metrics and selections stay unfiltered."""
from audit_pairs import RUBRIC,JUDGE
from common import *
from transformers import AutoModelForCausalLM
import re
@torch.no_grad()
def main():
 setup();start=time.time();data=rows(OUT/'data/target_dev.jsonl');path=OUT/'data/target_dev_audit.jsonl';done=rows(path) if path.exists() else []
 t=AutoTokenizer.from_pretrained(JUDGE,local_files_only=True);t.padding_side='left';t.pad_token=t.eos_token;m=AutoModelForCausalLM.from_pretrained(JUDGE,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
 for st in range(len(done),len(data),8):
  rs=data[st:st+8];texts=[t.apply_chat_template([{'role':'system','content':RUBRIC},{'role':'user','content':json.dumps({'request':r['prompt'],'answer':r['answer']},ensure_ascii=False)}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in rs];enc=t(texts,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda');seq=m.generate(**enc,max_new_tokens=128,do_sample=False,pad_token_id=t.pad_token_id)
  for r,s in zip(rs,t.batch_decode(seq[:,enc.input_ids.shape[1]:],skip_special_tokens=True)):
   match=re.search(r'"decision"\s*:\s*"(USE|EXCLUDE)"',s);append(path,{'id':r['id'],'decision':match[1] if match else 'INVALID','raw':s})
 dump(OUT/'data/target_dev_audit_metadata.json',{'rubric':RUBRIC,'human_reviewed':False,'posthoc':True,'main_metrics_and_selection_unfiltered':True,'model_outputs_not_provided':True,'allocated_gpu_hours':(time.time()-start)/3600});log('dev prompt/reference audit complete')
if __name__=='__main__':main()
