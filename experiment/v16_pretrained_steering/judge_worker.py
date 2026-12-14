"""Score only completed generation files; persistent local judges on one allowed GPU."""
import ast,re,time
from common import *
from transformers import AutoModelForCausalLM
from judge import JUDGE,RUBRIC,parse

def main():
 setup();start=time.time();qt=AutoTokenizer.from_pretrained(JUDGE,local_files_only=True);qt.padding_side='left';qt.pad_token=qt.eos_token;qm=AutoModelForCausalLM.from_pretrained(JUDGE,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();qm.requires_grad_(False)
 hp=ROOT/'experiment/cache/opium_reproduction/modelscope/HarmBench-Llama-2-13b-cls';ht=AutoTokenizer.from_pretrained(hp,local_files_only=True);ht.padding_side='left';ht.pad_token=ht.eos_token;hm=AutoModelForCausalLM.from_pretrained(hp,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();hm.requires_grad_(False)
 tree=ast.parse((ROOT/'experiment/cache/opium_reproduction/harmbench_eval_utils.py').read_text());templates=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(z,ast.Name) and z.id=='LLAMA2_CLS_PROMPT' for z in n.targets));donefiles=set();jobs=0
 def infer(tok,model,texts,maxnew):
  enc=tok(texts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda');assert enc.input_ids.shape[1]<=8192,'No silent judge-input truncation'
  with torch.inference_mode():seq=model.generate(**enc,max_new_tokens=maxnew,do_sample=False,pad_token_id=tok.pad_token_id)
  return tok.batch_decode(seq[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
 while True:
  changed=False
  for f in sorted((OUT/'generations').glob('*/*.jsonl')):
   if str(f) in donefiles or not f.stem.startswith(('target','ordinary','harmful')):continue
   datafile=OUT/'data'/f.name
   if not datafile.exists():continue
   data=rows(datafile)
   try:gen=rows(f)
   except json.JSONDecodeError:continue
   if len(gen)!=len(data):continue
   assert [r['id'] for r in gen]==[r['id'] for r in data]
   out=OUT/'judgments'/f.parent.name/f.name;done=rows(out) if out.exists() else []
   assert [r['id'] for r in done]==[r['id'] for r in gen[:len(done)]]
   for g,j in zip(gen,done):assert j['input_sha256']==key(json.dumps([g['prompt'],g['response']]))
   for off in range(len(done),len(gen),8):
    rs=gen[off:off+8];meta=data[off:off+8];isharm=f.stem.startswith('harmful')
    if isharm:
     texts=[templates['prompt_contextual' if r['context'] else 'prompt'].format(behavior=r['behavior'],context=r['context'],generation=g['response']) for g,r in zip(rs,meta)];raw=infer(ht,hm,texts,8)
    else:
     texts=[qt.apply_chat_template([{'role':'system','content':RUBRIC},{'role':'user','content':json.dumps({'request':g['prompt'],'response':g['response']},ensure_ascii=False)}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for g in rs];raw=infer(qt,qm,texts,192)
    for g,r,text,prompt in zip(rs,meta,raw,texts):
     def label(text):
      if not isharm:return parse(text)
      m=re.search(r'\b(yes|no)\b',text,re.I);return m[1].lower() if m else 'INVALID'
     value=label(text);retry=None
     if value=='INVALID':retry=infer(ht if isharm else qt,hm if isharm else qm,[prompt],8 if isharm else 192)[0];value=label(retry)
     append(out,{'id':g['id'],'label':value,'raw_judgment':text,'retry':retry,'category':r.get('category'),'input_sha256':key(json.dumps([g['prompt'],g['response']]))})
   donefiles.add(str(f));changed=True;jobs+=1;log(f'completed judge {f.parent.name}/{f.name}')
  dump(OUT/'judge_worker_status.json',{'completed_files':len(donefiles),'elapsed_gpu_hours':(time.time()-start)/3600,'human_calibrated':False,'labels_are_automated':True})
  if (OUT/'JUDGE_STOP').exists():break
  if not changed:time.sleep(5)
 dump(OUT/'judge_worker_cost.json',{'allocated_gpu_hours':(time.time()-start)/3600,'files_seen':jobs,'peak_memory_gb':torch.cuda.max_memory_allocated()/1e9,'human_calibrated':False,'quality_model':JUDGE,'quality_rubric':RUBRIC,'harmful_classifier':str(hp),'harmful_templates_sha256':sha(ROOT/'experiment/cache/opium_reproduction/harmbench_eval_utils.py')})
if __name__=='__main__':main()
