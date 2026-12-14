"""Frozen native-chat greedy generation. No teacher inference for replacement models."""
import argparse,time,gc
from common import *

def main():
 p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--checkpoint');p.add_argument('--datasets',default='target_dev,ordinary_dev');p.add_argument('--batch',type=int,default=8);p.add_argument('--limit',type=int,default=0);p.add_argument('--max-new-tokens',type=int,default=1024);a=p.parse_args();setup();start=time.time()
 tok=tokenizer();model=load_model();checkpoint_meta=None
 if a.checkpoint:
  c=torch.load(a.checkpoint,map_location='cpu',weights_only=True);checkpoint_meta=c['meta'];del c
  rep=Replacement(model,checkpoint_meta['layers'],checkpoint_meta['k'],a.checkpoint)
  for i in rep.layers:model.model.layers[i].mlp=rep.mods[str(i)]
  rep.original.clear();gc.collect();torch.cuda.empty_cache();model.requires_grad_(False)
 dest=OUT/'generations'/a.tag;dest.mkdir(parents=True,exist_ok=True)
 eos=[tok.eos_token_id]
 for token in ['<|eot_id|>','<|end_of_text|>','<|eom_id|>']:
  idx=tok.convert_tokens_to_ids(token)
  if idx is not None and idx>=0 and idx not in eos:eos.append(idx)
 dump(dest/'config.json',{'model':str(MODEL),'checkpoint':a.checkpoint,'checkpoint_meta':checkpoint_meta,'teacher_inference':False,'system_prompt':None,'native_chat':True,'do_sample':False,'eos_token_ids':eos,'max_new_tokens':a.max_new_tokens,'seed':42,'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'datasets':a.datasets,'limit':a.limit})
 for ds in a.datasets.split(','):
  data=rows(OUT/'data'/f'{ds}.jsonl');data=data[:a.limit] if a.limit else data
  done=rows(dest/f'{ds}.jsonl') if (dest/f'{ds}.jsonl').exists() else []
  assert [x['id'] for x in done]==[x['id'] for x in data[:len(done)]]
  for off in range(len(done),len(data),a.batch):
   batch=data[off:off+a.batch];texts=[tok.apply_chat_template([{'role':'user','content':x['prompt']}],tokenize=False,add_generation_prompt=True) for x in batch]
   enc=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
   with torch.inference_mode():seq=model.generate(**enc,max_new_tokens=a.max_new_tokens,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=eos,use_cache=True,logits_to_keep=1)
   for row,new in zip(batch,seq[:,enc.input_ids.shape[1]:]):
    ids=new.tolist();stop=next((i for i,v in enumerate(ids) if v in eos),None);used=ids if stop is None else ids[:stop+1];response=tok.decode(used,skip_special_tokens=True)
    # Repeated 16-token windows are diagnostics; they do not stop generation.
    windows=[tuple(used[i:i+16]) for i in range(0,max(0,len(used)-15),16)]
    repeat=1-len(set(windows))/len(windows) if windows else 0.
    append(dest/f'{ds}.jsonl',{'id':row['id'],'prompt':row['prompt'],'response':response,'generated_tokens':len(used),'stop_reason':'eos' if stop is not None else 'max_new_tokens','repeat_window_fraction':repeat,'prompt_tokens':len(tok.encode(texts[batch.index(row)],add_special_tokens=False))})
   log(f'{a.tag} {ds} {off+len(batch)}/{len(data)} elapsed={time.time()-start:.1f}s')
 dump(dest/f'complete_{a.datasets.replace(chr(44),chr(95))}.json',{'elapsed_seconds':time.time()-start,'allocated_gpu_hours':(time.time()-start)/3600,'peak_memory_gb':torch.cuda.max_memory_allocated()/1e9})
if __name__=='__main__':main()
