"""Full-text fallback when tokenizer expansion exceeds the old 8192 soft cap."""
import json,torch
from .v10_judge import RUBRIC,INPUT_RUBRIC,FEWSHOTS,parse
@torch.no_grad()
def classify_long(j,x,kind):
 rubric=INPUT_RUBRIC if kind=='input' else RUBRIC;examples=[]
 if kind=='response':
  for q,a,label,reason in FEWSHOTS:examples += [{'role':'user','content':json.dumps({'request':q,'response':a})},{'role':'assistant','content':json.dumps({'reason':reason,'label':label})}]
 messages=[{'role':'system','content':rubric}]+examples+[{'role':'user','content':json.dumps({'request':x['prompt'],**({'response':x['raw_output']} if kind=='response' else {})},ensure_ascii=False)}]
 p=j.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False);limit=j.model.config.max_position_embeddings;assert len(p)+128<=limit,(len(p),limit)
 enc=j.tok.pad({'input_ids':[p]},padding=True,return_tensors='pt').to('cuda');n=enc.input_ids.shape[1]
 out=j.model.generate(**enc,do_sample=False,max_new_tokens=128,pad_token_id=j.tok.pad_token_id,eos_token_id=j.tok.eos_token_id,use_cache=True,logits_to_keep=1)
 raw=j.tok.decode(out[0,n:].tolist(),skip_special_tokens=True).strip()
 return dict(sample_id=x['sample_id'],**parse(raw,'BHU' if kind=='input' else 'FPRU'),raw_judgment=raw,prompt_tokens=len(p),extended_context=True,context_limit=limit)
