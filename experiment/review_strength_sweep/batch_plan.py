from prepare import *
from transformers import AutoTokenizer

def main():
 plan={};models=read(BASE/'models.json');caps={'gemma3_4b':256,'llama31_8b':256,'gemma3_12b':128};paths={'gemma3_4b':'gemma-3-4b-it','llama31_8b':'Llama-3.1-8B-Instruct','gemma3_12b':'gemma-3-12b-it'}
 for model in models:
  t=AutoTokenizer.from_pretrained(ROOT/'experiment/cache/models'/paths[model],local_files_only=True);lengths={};data={};cap=caps[model]
  for split in ['dev','test']:
   data[split]=rows(BASE/model/'data'/f'safety_{split}.jsonl');lengths[split]=[len(t.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=True,add_generation_prompt=True,return_dict=False,**({} if model=='gemma3_4b' else {'date_string':'24 Sep 2026'}))) for r in data[split]]
  # Keep each padded prefill and full2048 cache no larger than the tested full-length dev fixture.
  pilot_max=max(lengths['dev'][:cap]);prefill_budget=32768 if model=='gemma3_12b' else 65536;cache_budget=cap*(pilot_max+2048);splits={}
  for split,ls in lengths.items():
   chunks=[];start=0
   while start<len(ls):
    n=0;maximum=0
    while start+n<len(ls) and n<cap:
     nxt=max(maximum,ls[start+n]);nn=n+1
     if nn*nxt>prefill_budget or nn*(nxt+2048)>cache_budget:break
     n=nn;maximum=nxt
    if n==0:n=1;maximum=ls[start]
    chunks.append(dict(start=start,end=start+n,n=n,max_prompt_tokens=maximum,padded_prefill=n*maximum,padded_full_cache=n*(maximum+2048),ids=[r['id'] for r in data[split][start:start+n]]));start+=n
   splits[split]=dict(n=len(ls),min_tokens=min(ls),max_tokens=max(ls),lengths=ls,chunks=chunks)
  plan[model]=dict(max_batch=cap,pilot_max_prompt=pilot_max,max_padded_prefill_tokens=prefill_budget,max_padded_input_plus_2048_tokens=cache_budget,order='original frozen rows; chunk boundaries depend only on prompt lengths, shared by every seed/method/alpha',splits=splits)
  print(model,'cap',cap,'max', {s:max(ls) for s,ls in lengths.items()},'chunks',{s:len(z['chunks']) for s,z in splits.items()},flush=True)
 dump(BASE/'batch_plan.json',plan)
 p=read(BASE/'protocol.json');p['generation']['batch_by_model']=caps;p['generation']['batch_plan_sha256']=sha(BASE/'batch_plan.json');p['generation']['batch_policy']='frozen original-order chunks bounded by model max_batch and padded input/full2048 budgets from full-length engineering fixture; identical boundaries for every method/alpha/seed';dump(BASE/'protocol.json',p)
if __name__=='__main__':main()
