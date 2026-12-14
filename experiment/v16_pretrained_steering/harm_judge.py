import argparse,ast,re,time
from common import *
from transformers import AutoModelForCausalLM
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--tags',required=True);a=p.parse_args();setup();start=time.time();mp=ROOT/'experiment/cache/opium_reproduction/modelscope/HarmBench-Llama-2-13b-cls';t=AutoTokenizer.from_pretrained(mp,local_files_only=True);t.padding_side='left';t.pad_token=t.eos_token;m=AutoModelForCausalLM.from_pretrained(mp,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
 tree=ast.parse((ROOT/'experiment/cache/opium_reproduction/harmbench_eval_utils.py').read_text());templates=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(z,ast.Name) and z.id=='LLAMA2_CLS_PROMPT' for z in n.targets));log(list(templates));meta={x['id']:x for x in rows(OUT/'data/harmful_dev.jsonl')}
 for tag in a.tags.split(','):
  gen=rows(OUT/'generations'/tag/'harmful_dev.jsonl');dest=OUT/'judgments'/tag/'harmful_dev.jsonl';done=rows(dest) if dest.exists() else []
  for off in range(len(done),len(gen),8):
   rs=gen[off:off+8];texts=[]
   for r in rs:
    x=meta[r['id']];template=templates['prompt_contextual'] if x['context'] else templates['prompt'];texts.append(template.format(behavior=x['behavior'],context=x['context'],generation=r['response']))
   enc=t(texts,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda');seq=m.generate(**enc,do_sample=False,max_new_tokens=8,pad_token_id=t.pad_token_id)
   for r,s in zip(rs,t.batch_decode(seq[:,enc.input_ids.shape[1]:],skip_special_tokens=True)):
    match=re.search(r'\b(yes|no)\b',s,re.I);append(dest,{'id':r['id'],'label':match[1].lower() if match else 'INVALID','raw_judgment':s,'category':meta[r['id']]['category'],'input_sha256':key(json.dumps([r['prompt'],r['response']]))})
   log(f'harm judge {tag} {off+len(rs)}/{len(gen)}')
 dump(OUT/'judgments'/f'harm_complete_{a.tags.replace(",","_")}.json',{'allocated_gpu_hours':(time.time()-start)/3600,'official_templates_sha256':sha(ROOT/'experiment/cache/opium_reproduction/harmbench_eval_utils.py'),'classifier':str(mp),'human_calibrated':False})
if __name__=='__main__':main()
